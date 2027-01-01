from app.monitoring.benchmark import (
    run_benchmark,
    get_benchmark_summary,
)


def main():

    print("=" * 65)
    print("       ADAPTIVE AI - MODEL BENCHMARKING ENGINE")
    print("=" * 65)

    results = run_benchmark()

    print("\n\n" + "=" * 65)
    print("                 BENCHMARK SUMMARY")
    print("=" * 65)

    summary = get_benchmark_summary()

    if not summary:
        print("No benchmark results available.")
        return

    for item in summary:
        success_rate = item["successful_runs"] / item["total_runs"] * 100

        print(f"\nModel: {item['model']}")
        print(f"Task: {item['task']}")
        print(f"Total runs: {item['total_runs']}")
        print(f"Successful runs: {item['successful_runs']}")
        print(f"Success rate: {success_rate:.2f}%")
        print(f"Average latency: {item['average_latency_ms']} ms")
        print(
            "Average response length: " f"{item['average_response_length']} characters"
        )
        print(f"Average token usage: {item['average_token_usage']}")

    print("\n" + "=" * 65)
    print(f"Benchmark executions this run: {len(results)}")
    print("Results saved in data/benchmark.db")
    print("=" * 65)


if __name__ == "__main__":
    main()
