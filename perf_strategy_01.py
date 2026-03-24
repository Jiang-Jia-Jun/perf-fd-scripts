#!/usr/bin/env python3
"""
Strategy 1: Fixed Service URL Scheduling for Multi-turn Dialog Benchmark

Features:
- Each multi-turn data file is always sent to the same service URL
- New files are assigned to the service with the lowest current load
- A service cannot accept new files until one of its assigned files is fully processed
- Ensures Cache affinity for multi-turn conversations

Usage:
    python perf_strategy_01.py \
        --file-list file.list \
        --urls http://127.0.0.1:8194,http://127.0.0.1:8195,http://127.0.0.1:8196 \
        --max-concurrent 12,12,12 \
        --output-report report_strategy1.json
"""

import argparse
import json
import logging
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from threading import Lock, Condition
from typing import Dict, List, Optional

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


# ---------- Data Structures ----------
@dataclass
class ServiceWorker:
    """Represents a single inference service worker with concurrent limit."""
    url: str
    max_concurrent: int
    current_concurrent: int = 0
    assigned_files: set = field(default_factory=set)  # Set of file paths currently assigned

    def can_accept_new_file(self) -> bool:
        return self.current_concurrent < self.max_concurrent

    def assign_file(self, file_path: str):
        self.assigned_files[file_path] = True
        self.current_concurrent += 1

    def release_file(self, file_path: str):
        if file_path in self.assigned_files:
            del self.assigned_files[file_path]
            self.current_concurrent -= 1


@dataclass
class RequestResult:
    """Result of a single request."""
    source_file: str
    line_no: int
    turn_id: int
    success: bool
    request_time: float
    error: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_hit: bool = False
    cache_tokens: int = 0


# ---------- Shared State ----------
class GlobalState:
    """Thread-safe shared state for the benchmark."""
    def __init__(self, service_workers: List[ServiceWorker]):
        self.service_workers = service_workers
        self._lock = Lock()
        self._condition = Condition(self._lock)

        # Progress tracking
        self.files_completed = 0
        self.total_files = 0
        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0

        # Statistics
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cache_hit_tokens = 0
        self.cache_hit_count = 0
        self.cache_miss_count = 0

        # Per-service stats
        self.service_stats = {sw.url: {"requests": 0, "total_time": 0.0} for sw in service_workers}

    def get_least_loaded_service(self) -> Optional[ServiceWorker]:
        """Get the service with the lowest current load."""
        with self._lock:
            available = [sw for sw in self.service_workers if sw.can_accept_new_file()]
            if not available:
                return None
            return min(available, key=lambda sw: sw.current_concurrent)

    def wait_for_available_slot(self, timeout: float = 60.0) -> Optional[ServiceWorker]:
        """Wait until a service has an available slot."""
        with self._condition:
            deadline = time.time() + timeout
            while time.time() < deadline:
                service = self.get_least_loaded_service()
                if service:
                    return service
                # Wait for a signal when a file completes
                self._condition.wait(0.1)
        return None

    def record_request(self, result: RequestResult, service_url: str, request_time: float):
        """Record request statistics."""
        with self._lock:
            self.total_requests += 1
            if result.success:
                self.successful_requests += 1
                self.total_input_tokens += result.prompt_tokens
                self.total_output_tokens += result.completion_tokens
                if result.cache_hit:
                    self.cache_hit_count += 1
                    self.total_cache_hit_tokens += result.cache_tokens
                else:
                    self.cache_miss_count += 1
            else:
                self.failed_requests += 1

            # Per-service stats (service_url is guaranteed to be in service_stats)
            self.service_stats[service_url]["requests"] += 1
            self.service_stats[service_url]["total_time"] += request_time

    def file_completed(self, service: ServiceWorker, file_path: str):
        """Mark a file as completed and notify waiting threads."""
        with self._condition:
            service.release_file(file_path)
            self.files_completed += 1
            self._condition.notify_all()


# ---------- Non-streaming Request ----------
def send_request(
    url: str,
    payload: dict,
    timeout: int = 600,
) -> RequestResult:
    """
    Send a non-streaming POST request to the inference service.
    Returns a RequestResult with all metrics.
    """
    headers = {"Content-Type": "application/json"}
    # Ensure non-streaming mode
    payload["stream"] = False

    result = RequestResult(
        source_file="",
        line_no=0,
        turn_id=0,
        success=False,
        request_time=0.0,
    )

    t0 = time.perf_counter()
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        result.request_time = time.perf_counter() - t0

        if resp.status_code >= 400:
            result.error = f"{resp.status_code} {resp.reason}: {resp.text[:500]}"
            return result

        resp.raise_for_status()
        response_data = resp.json()

        # Extract usage information from response
        usage = response_data.get("usage", {})
        result.success = True
        result.prompt_tokens = usage.get("prompt_tokens", 0)
        result.completion_tokens = usage.get("completion_tokens", 0)
        result.total_tokens = usage.get("total_tokens", 0)

        # Cache-related metrics (may vary by service implementation)
        if "prompt_cache_hit_tokens" in usage:
            result.cache_tokens = usage.get("prompt_cache_hit_tokens", 0)
            result.cache_hit = result.cache_tokens > 0
        elif "cache_tokens" in usage:
            result.cache_tokens = usage.get("cache_tokens", 0)
            result.cache_hit = result.cache_tokens > 0

    except requests.exceptions.RequestException as e:
        result.request_time = time.perf_counter() - t0
        result.error = str(e)
    except json.JSONDecodeError as e:
        result.error = f"JSON decode error: {e}"
    except Exception as e:
        result.error = f"Unexpected error: {e}"

    return result


# ---------- Process Multi-turn File ----------
def process_multi_turn_file(
    file_path: str,
    service: ServiceWorker,
    state: GlobalState,
    output_dir: Optional[str],
    timeout: int,
) -> List[RequestResult]:
    """
    Process a single multi-turn data file sequentially.
    All requests go to the same service (strategy 1).
    """
    results = []
    file_path = file_path.strip()

    if not file_path or not os.path.isfile(file_path):
        logger.warning("Skipping non-existent file: %s", file_path)
        return results

    basename = os.path.basename(file_path)
    logger.info("[%s] Starting processing on service %s", basename, service.url)

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue

                try:
                    # Parse line format: turn_id\tjson_payload
                    items = line.split("\t")
                    if len(items) < 2:
                        logger.warning("[%s] Line %d: Invalid format, skipping", basename, line_no)
                        continue

                    turn_id = int(items[0].strip())
                    payload = json.loads(items[1].strip())

                    # Prepare payload
                    payload["stream"] = False
                    # Note: Not setting min_tokens as it may vary by use case

                    # Send request
                    result = send_request(service.url, payload, timeout=timeout)
                    result.source_file = basename
                    result.line_no = line_no
                    result.turn_id = turn_id

                    # Record statistics
                    state.record_request(result, service.url, result.request_time)

                    if result.success:
                        logger.info(
                            "[%s] Line %d (turn %d) success - time=%.3fs in=%d out=%d cache=%s",
                            basename, line_no, turn_id, result.request_time,
                            result.prompt_tokens, result.completion_tokens,
                            "hit" if result.cache_hit else "miss",
                        )
                    else:
                        logger.error("[%s] Line %d (turn %d) failed: %s", basename, line_no, turn_id, result.error)

                    results.append(result)

                except (ValueError, json.JSONDecodeError) as e:
                    logger.error("[%s] Line %d: Parse error: %s", basename, line_no, e)
                    state.record_request(
                        RequestResult(source_file=basename, line_no=line_no, turn_id=0,
                                     success=False, request_time=0.0, error=str(e)),
                        service.url, 0.0
                    )

    except Exception as e:
        logger.exception("[%s] Unhandled error: %s", basename, e)

    # Save detailed results if output_dir is specified
    if output_dir and results:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, basename + ".result.jsonl")
        with open(out_path, "w", encoding="utf-8") as fout:
            for r in results:
                summary = {
                    "source_file": r.source_file,
                    "line_no": r.line_no,
                    "turn_id": r.turn_id,
                    "success": r.success,
                    "request_time": r.request_time,
                    "prompt_tokens": r.prompt_tokens,
                    "completion_tokens": r.completion_tokens,
                    "total_tokens": r.total_tokens,
                    "cache_hit": r.cache_hit,
                    "cache_tokens": r.cache_tokens,
                    "error": r.error,
                }
                fout.write(json.dumps(summary, ensure_ascii=False) + "\n")

    # Mark file as completed
    state.file_completed(service, file_path)
    logger.info("[%s] Completed - %d requests processed", basename, len(results))

    return results


# ---------- Scheduler ----------
def scheduler(
    data_files: List[str],
    state: GlobalState,
    output_dir: Optional[str],
    timeout: int,
    max_workers: int,
) -> None:
    """
    Scheduler that assigns files to services and processes them concurrently.
    Implements strategy 1: fixed service URL per file.
    """
    state.total_files = len(data_files)
    file_queue = deque(data_files)

    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="worker") as executor:
        futures = {}

        # Initial submission of work
        while file_queue:
            service = state.wait_for_available_slot(timeout=1.0)
            if service is None:
                break

            file_path = file_queue.popleft()
            service.assign_file(file_path)

            future = executor.submit(
                process_multi_turn_file,
                file_path,
                service,
                state,
                output_dir,
                timeout,
            )
            futures[future] = (file_path, service)

            logger.info(
                "Assigned %s to %s (concurrent: %d/%d)",
                os.path.basename(file_path), service.url,
                service.current_concurrent, service.max_concurrent,
            )

        # Process completed futures and submit new work
        for future in as_completed(futures):
            file_path, service = futures[future]
            try:
                future.result()
            except Exception as e:
                logger.exception("Worker exception for %s: %s", file_path, e)
                # Still need to release the file slot
                state.file_completed(service, file_path)

            del futures[future]

            # Try to submit new work
            while file_queue:
                new_service = state.wait_for_available_slot(timeout=0.1)
                if new_service is None:
                    break

                new_file_path = file_queue.popleft()
                new_service.assign_file(new_file_path)

                new_future = executor.submit(
                    process_multi_turn_file,
                    new_file_path,
                    new_service,
                    state,
                    output_dir,
                    timeout,
                )
                futures[new_future] = (new_file_path, new_service)

                logger.info(
                    "Assigned %s to %s (concurrent: %d/%d)",
                    os.path.basename(new_file_path), new_service.url,
                    new_service.current_concurrent, new_service.max_concurrent,
                )

            # Progress log
            if state.files_completed % 10 == 0 and state.files_completed > 0:
                with state._lock:
                    logger.info(
                        "[Progress] Files: %d/%d | Requests: %d done, %d failed | Cache: %d hits",
                        state.files_completed, state.total_files,
                        state.successful_requests, state.failed_requests,
                        state.cache_hit_count,
                    )


# ---------- Report Generation ----------
def generate_report(
    state: GlobalState,
    strategy_name: str,
    elapsed_time: float,
) -> dict:
    """Generate performance report."""
    total_cache_requests = state.cache_hit_count + state.cache_miss_count
    cache_hit_rate = state.cache_hit_count / total_cache_requests if total_cache_requests > 0 else 0.0

    report = {
        "strategy": strategy_name,
        "total_time_seconds": round(elapsed_time, 2),
        "total_requests": state.total_requests,
        "successful_requests": state.successful_requests,
        "failed_requests": state.failed_requests,
        "total_input_tokens": state.total_input_tokens,
        "total_output_tokens": state.total_output_tokens,
        "cache_hit_count": state.cache_hit_count,
        "cache_miss_count": state.cache_miss_count,
        "cache_hit_rate": round(cache_hit_rate, 4),
        "cache_hit_tokens": state.total_cache_hit_tokens,
        "average_request_time_seconds": round(
            sum(s["total_time"] for s in state.service_stats.values()) / state.successful_requests
            if state.successful_requests > 0 else 0.0,
            3,
        ),
        "per_service_stats": [],
    }

    for service in state.service_workers:
        stats = state.service_stats[service.url]
        avg_time = stats["total_time"] / stats["requests"] if stats["requests"] > 0 else 0.0
        report["per_service_stats"].append({
            "url": service.url,
            "max_concurrent": service.max_concurrent,
            "requests_processed": stats["requests"],
            "total_time": round(stats["total_time"], 2),
            "average_time": round(avg_time, 3),
        })

    return report


# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser(
        description="Strategy 1: Fixed Service URL Scheduling for Multi-turn Dialog Benchmark"
    )
    parser.add_argument(
        "--file-list",
        required=True,
        help="Path to file.list, each line is a path to a multi-turn data file",
    )
    parser.add_argument(
        "--urls",
        required=True,
        help="Comma-separated list of inference service URLs",
    )
    parser.add_argument(
        "--max-concurrent",
        required=True,
        help="Concurrent limit per service. Single value for all services, or comma-separated for each service",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Request timeout in seconds (default: 600)",
    )
    parser.add_argument(
        "--output-report",
        default="perf_report_strategy1.json",
        help="Path to save performance report (default: perf_report_strategy1.json)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to save detailed per-file results (optional)",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Maximum number of worker threads for file processing (default: num files)",
    )
    args = parser.parse_args()

    # Parse URLs
    urls = [url.strip() for url in args.urls.split(",") if url.strip()]
    if not urls:
        logger.error("No valid URLs provided")
        sys.exit(1)

    # Parse concurrent limits
    concurrent_limits = [limit.strip() for limit in args.max_concurrent.split(",") if limit.strip()]
    if len(concurrent_limits) == 1:
        # Apply same limit to all services
        max_concurrent = int(concurrent_limits[0])
        limits = [max_concurrent] * len(urls)
    elif len(concurrent_limits) == len(urls):
        limits = [int(limit) for limit in concurrent_limits]
    else:
        logger.error(
            "Number of concurrent limits (%d) must be 1 or match number of URLs (%d)",
            len(concurrent_limits), len(urls)
        )
        sys.exit(1)

    # Create service workers
    service_workers = [
        ServiceWorker(url=url, max_concurrent=limit)
        for url, limit in zip(urls, limits)
    ]

    total_concurrent = sum(limits)
    logger.info(
        "Strategy 1: Fixed Service URL Scheduling"
    )
    logger.info("Services: %s", urls)
    logger.info("Concurrent limits: %s", limits)
    logger.info("Total concurrent capacity: %d", total_concurrent)

    # Read file list
    if not os.path.isfile(args.file_list):
        logger.error("file list not found: %s", args.file_list)
        sys.exit(1)

    with open(args.file_list, "r", encoding="utf-8") as f:
        data_files = [line.strip() for line in f if line.strip()]

    if not data_files:
        logger.error("file list is empty")
        sys.exit(1)

    # Determine max workers
    max_workers = args.max_workers if args.max_workers else len(data_files)

    # Initialize global state
    state = GlobalState(service_workers)

    logger.info("Loaded %d multi-turn data files", len(data_files))
    logger.info("Starting benchmark...")

    # Run scheduler
    t_start = time.perf_counter()
    try:
        scheduler(data_files, state, args.output_dir, args.timeout, max_workers)
    except KeyboardInterrupt:
        logger.warning("Benchmark interrupted by user")
    except Exception as e:
        logger.exception("Benchmark failed: %s", e)
        sys.exit(1)
    elapsed = time.perf_counter() - t_start

    # Generate and save report
    logger.info("=" * 60)
    logger.info("Benchmark completed in %.2fs", elapsed)
    logger.info(
        "Files: %d/%d | Requests: %d done, %d failed",
        state.files_completed, state.total_files,
        state.successful_requests, state.failed_requests,
    )
    logger.info(
        "Tokens: input=%d output=%d | Cache: %d hits, %d misses (%.1f%%)",
        state.total_input_tokens, state.total_output_tokens,
        state.cache_hit_count, state.cache_miss_count,
        100 * (state.cache_hit_count / (state.cache_hit_count + state.cache_miss_count))
        if (state.cache_hit_count + state.cache_miss_count) > 0 else 0.0,
    )

    report = generate_report(state, "strategy_01", elapsed)

    with open(args.output_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info("Report saved to %s", args.output_report)


if __name__ == "__main__":
    main()
