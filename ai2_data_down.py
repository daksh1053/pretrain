import os
os.environ["HF_TOKEN"] = ""
os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
# Add environment variables for better performance

import time
import logging
from huggingface_hub import HfApi, list_repo_files
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import backoff

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure retry strategy
retry_strategy = Retry(
    total=5,  # number of retries
    backoff_factor=1,  # wait 1, 2, 4, 8, 16 seconds between retries
    status_forcelist=[429, 500, 502, 503, 504],  # HTTP status codes to retry on
)
adapter = HTTPAdapter(max_retries=retry_strategy)
session = requests.Session()
session.mount("https://", adapter)
session.mount("http://", adapter)

@backoff.on_exception(backoff.expo, 
                     (requests.exceptions.RequestException, 
                      requests.exceptions.ConnectionError,
                      requests.exceptions.Timeout),
                     max_tries=5)
def download_file(filename, local_dir, progress_bar):
    api = HfApi()
    local_path = os.path.join(local_dir, filename)
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    
    # Check if file already exists
    if os.path.exists(local_path):
        logger.info(f"Skipping {filename} - already downloaded")
        progress_bar.update(1)
        return filename
    
    try:
        # Download file
        file_info = api.hf_hub_download(
            repo_id="allenai/olmo-mix-1124",
            repo_type="dataset",
            filename=filename,
            local_dir=local_dir,
            token=os.environ["HF_TOKEN"],
            local_dir_use_symlinks=False
        )
        
        # Update progress bar
        progress_bar.update(1)
        return filename
    except Exception as e:
        logger.error(f"Error downloading {filename}: {str(e)}")
        raise  # Re-raise the exception for backoff to handle

def download_dataset():
    logger.info("Starting download...")
    start_time = time.time()
    
    local_dir = "./ai2/"
    api = HfApi()
    
    # List all files in the dataset
    files = list_repo_files(
        repo_id="allenai/olmo-mix-1124",
        repo_type="dataset",
        token=os.environ["HF_TOKEN"]
    )
    
    # Filter for parquet files in the 10BT sample
    jsonl_files = [f for f in files if f.startswith("data/dclm/raw/hero-run-fasttext_for_HF/filtered/OH_eli5_vs_rw_v2_bigram_200k_train/fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train/processed_data/global-shard_01_of_10/local-shard_0_of_10") and f.endswith(".jsonl.zstd")]
    
    logger.info(f"Found {len(jsonl_files)} parquet files to download")
    
    # Create progress bar
    progress_bar = tqdm(total=len(jsonl_files), desc="Downloading files", unit="file")
    
    # Download files in parallel
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(download_file, filename, local_dir, progress_bar): filename for filename in jsonl_files}
        
        for future in as_completed(futures):
            filename = futures[future]
            try:
                downloaded_file = future.result()
                logger.info(f"Completed download of {downloaded_file}")
            except Exception as e:
                logger.error(f"Error downloading {filename}: {str(e)}")
    
    progress_bar.close()
    download_time = time.time() - start_time
    logger.info(f"Download completed in {download_time:.2f} seconds")
    logger.info(f"Downloaded to: {local_dir}")

download_dataset()