import os
import threading
import zstandard
import json
import csv
from urllib.parse import urlparse
import re
from datetime import datetime
import logging
import io
from tqdm import tqdm
from queue import Queue
import time

# Shared lock for tqdm updates from multiple threads if needed
_tqdm_lock = threading.Lock()

# --- Configuration (adjust as needed) --------------------------------------------------------
# NOTE: per user rule, we keep configuration as plain variables – no argument parsing.
main_dir = (
    r"E:\hf_cache\hub\datasets--allenai--olmo-mix-1124\\"
    r"snapshots\166bbe2db8563a30388e37b4cfd753b8252f3622\data\dclm\raw\hero-run-fasttext_for_HF\\"
    r"filtered\OH_eli5_vs_rw_v2_bigram_200k_train\fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train\processed_data"
)



output_dir = r"F:\temp_filtered_jsonl"
NUM_THREADS = 16  # spawn 16 threads
LOCAL_SHARDS = list(range(10))  # local-shard_0_of_10 … local-shard_9_of_10
GLOBAL_SHARD_RANGE = range(8, 11)  # Only process global-shard_06_of_10 … global-shard_10_of_10
# ---------------------------------------------------------------------------------------------

# === File-level processing helpers ===========================================================

#  th_log(thread_id, )

def process_jsonl_file(
    file_path: str,
    output_csv_path: str,
    global_shard: int,
    local_shard: int,
    thread_id: int,
):
    """Decompress `file_path`, extract required fields, write to `output_csv_path`."""
    log_str = ""
    t_0 = time.time()
    try:
        with open(output_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow([
                'Global_shard',
                'local_shard',
                'element_index',
                'url',
                'domain',
                'extraction_date',
                'en_score',
                'content_length',
                'duplicates_on_cc',
            ])
            t_1 = time.time()
            log_str += f"{thread_id} csv_init  {t_1 - t_0} : {t_1 - t_0}\n"

            dctx = zstandard.ZstdDecompressor()
            with open(file_path, 'rb') as ifh:
                with dctx.stream_reader(ifh) as reader:
                    with io.TextIOWrapper(reader, encoding='utf-8') as text_stream:
                        t_2 = time.time()
                        t_prev = time.time()
                        log_str += f"{thread_id} process_start {t_2 - t_0} : {t_2 - t_1}\n"
                        for element_index, line in enumerate(text_stream):
                            t_loop = time.time()
                            log_str += f"{thread_id} ind {element_index} {t_loop - t_prev} : {t_loop - t_0}\n"
                            t_prev = t_loop
                            try:
                                json_obj = json.loads(line)
                                t_3 = time.time()
                                log_str += f"{thread_id} json load {t_3 - t_prev} : {t_3 - t_0}\n"

                                url = json_obj.get('url')
                                domain = urlparse(url).netloc if url else None

                                metadata = json_obj.get('metadata', {})
                                extraction_date_str = metadata.get('WARC-Date')
                                extraction_date = ''
                                if extraction_date_str:
                                    try:
                                        dt = datetime.fromisoformat(extraction_date_str.replace('Z', '+00:00'))
                                        extraction_date = dt.date().isoformat()
                                    except ValueError:
                                        extraction_date = extraction_date_str.split('T')[0]

                                content_length = metadata.get('Content-Length')
                                lang_scores = json_obj.get('language_id_whole_page_fasttext', {})
                                en_score = lang_scores.get('en')
                                duplicates = json_obj.get('bff_contained_ngram_count_before_dedupe')

                                t_4 = time.time()
                                log_str += f"{thread_id} extraction {t_4 - t_3} : {t_4 - t_0}\n"

                                csv_writer.writerow([
                                    global_shard,
                                    local_shard,
                                    element_index,
                                    url,
                                    domain,
                                    extraction_date,
                                    en_score,
                                    content_length,
                                    duplicates,
                                ])

                                t_5 = time.time()
                                log_str += f"{thread_id} csv write {t_5 - t_4} : {t_5 - t_0}\n"

                            except (json.JSONDecodeError, KeyError, TypeError) as e:
                                logging.error(
                                    "Thread %s: Error processing line in %s: %s",
                                    thread_id,
                                    os.path.basename(file_path),
                                    e,
                                )

                        with open(f"log_{thread_id}", 'a') as f:
                            f.write(log_str)


    except (IOError, zstandard.ZstdError) as e:
        logging.error("Thread %s: Error processing file %s: %s", thread_id, file_path, e)



def file_worker(
    thread_id: int,
    queue: Queue,
    input_dir: str,
    output_dir_for_shard: str,
    global_shard: int,
    local_shard: int,
    pbar,
):
    """Worker that consumes file names from `queue` and processes them."""
    while True:
        try:
            filename = queue.get_nowait()
        except Exception:
            break  # no more files

        file_path = os.path.join(input_dir, filename)
        output_csv_path = os.path.join(output_dir_for_shard, filename.replace('.jsonl.zstd', '.csv'))

        process_jsonl_file(file_path, output_csv_path, global_shard, local_shard, thread_id)

        # Safely update the shared progress bar
        with _tqdm_lock:
            pbar.update(1)

        queue.task_done()


# ---------------------------------------------------------------------------------------------


if __name__ == "__main__":
    os.makedirs(output_dir, exist_ok=True)

    log_file_path = os.path.join(output_dir, 'processing.log')
    logging.basicConfig(
        filename=log_file_path,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
    )

    for global_idx in GLOBAL_SHARD_RANGE:
        print(f"\n=== Processing global-shard_{global_idx:02d}_of_10 ===")

        for local_shard in LOCAL_SHARDS:
            relative_subdir = f"global-shard_{global_idx:02d}_of_10/local-shard_{local_shard}_of_10"
            input_subdir_path = os.path.join(main_dir, relative_subdir)

            if not os.path.isdir(input_subdir_path):
                continue  # skip if directory doesn't exist

            current_output_dir = os.path.join(output_dir, relative_subdir)
            os.makedirs(current_output_dir, exist_ok=True)

            try:
                files_in_dir = sorted(
                    [f for f in os.listdir(input_subdir_path) if f.endswith('.jsonl.zstd')]
                )
            except OSError as err:
                logging.warning("Cannot list %s – %s", input_subdir_path, err)
                continue

            if not files_in_dir:
                continue

            print(
                f"  -> local-shard_{local_shard}_of_10: {len(files_in_dir)} files "
                f"(processing with {NUM_THREADS} threads)"
            )

            # Create shared progress bar for this directory
            pbar = tqdm(
                total=len(files_in_dir),
                desc=f"{relative_subdir}",
                position=NUM_THREADS,  # display after worker bars
                leave=False,
            )

            q_files: Queue = Queue()
            for fname in files_in_dir:
                q_files.put(fname)

            threads = []
            for i in range(NUM_THREADS):
                t = threading.Thread(
                    target=file_worker,
                    args=(
                        i + 1,
                        q_files,
                        input_subdir_path,
                        current_output_dir,
                        global_idx,
                        local_shard,
                        pbar,
                    ),
                )
                t.start()
                threads.append(t)

            q_files.join()
            for t in threads:
                t.join()

            pbar.close()

            print(
                f"     Completed local-shard_{local_shard}_of_10 for global-shard_{global_idx:02d}_of_10"
            )

        print(f"Finished global-shard_{global_idx:02d}_of_10")

    print("All processing completed.") 