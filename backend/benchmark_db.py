import sys
import time
import tracemalloc
from pathlib import Path
import psutil

# Add project root to Python path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.rag import extract_full_pdf_text


def benchmark_pdf(pdf_path):
    import threading

    print("\nStarting PDF extraction benchmark...")

    process = psutil.Process()
    start_ram = process.memory_info().rss / (1024 * 1024)

    peak_ram = [start_ram]
    stop_monitoring = threading.Event()

    def monitor_memory():
        while not stop_monitoring.is_set():
            current_ram = process.memory_info().rss / (1024 * 1024)

            peak_ram[0] = max(peak_ram[0], current_ram)

            stop_monitoring.wait(0.01)

    monitor_thread = threading.Thread(target=monitor_memory)

    tracemalloc.start()
    start_time = time.perf_counter()

    try:
        monitor_thread.start()

        extracted_text = extract_full_pdf_text(pdf_path)

        end_time = time.perf_counter()

    finally:
        stop_monitoring.set()

        if monitor_thread.is_alive():
            monitor_thread.join()

    try:
        current_memory, peak_memory = tracemalloc.get_traced_memory()
        end_ram = process.memory_info().rss / (1024 * 1024)

        print("\n----- BENCHMARK RESULTS -----")
        print(f"Extraction time: {end_time - start_time:.2f} seconds")
        print(f"Extracted characters: {len(extracted_text)}")
        print(f"Peak traced memory: {peak_memory / (1024 * 1024):.2f} MB")
        print(f"RAM before extraction: {start_ram:.2f} MB")
        print(f"RAM after extraction: {end_ram:.2f} MB")
        print(f"RAM difference: {end_ram - start_ram:.2f} MB")
        print(f"Peak RAM during extraction: {peak_ram[0]:.2f} MB")
        print(f"Peak RAM increase: {peak_ram[0] - start_ram:.2f} MB")
        print("-----------------------------")

    finally:
        tracemalloc.stop()
if __name__ == "__main__":
    pdf_path = input("Enter PDF path: ").strip().strip('"')

    benchmark_pdf(pdf_path)        