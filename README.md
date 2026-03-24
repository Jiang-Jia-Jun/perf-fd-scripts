  # Strategy 1: Fixed Service URL (same service per file)
  ```
  python perf_strategy_01.py \
      --file-list file.list \
      --urls http://127.0.0.1:8194,http://127.0.0.1:8195,http://127.0.0.1:8196 \
      --max-concurrent 12,12,12 \
      --output-report report_strategy1.json
  ```

  # Strategy 2: Dynamic Load Balancing
  ```
  python perf_strategy_02.py \
      --file-list file.list \
      --urls http://127.0.0.1:8194,http://127.0.0.1:8195,http://127.0.0.1:8196 \
      --max-concurrent 12,12,12 \
      --output-report report_strategy2.json
  ```
