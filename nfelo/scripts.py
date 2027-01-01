## external ##
from dotenv import load_dotenv

## local ##
from .external_client import PACKAGE, ExternalClient


OUTPUT_FILES = [
    'nfelo_games.csv',
    'historic_projected_spreads.csv',
    'elo_snapshot.csv',
    'prediction_tracker.csv',
]


def fetch_nfelo() -> str:
    '''
    Download the public nfelo CSVs into output_data/.

    Parameters:
    - None. Uses STORAGE_URL, STORAGE_KEY and NFELO_STORAGE_PATH.

    Returns:
    - The absolute path to the output directory.

    Raises:
    - RuntimeError if storage settings are invalid or a download fails.
    - requests.RequestException if a request cannot complete.
    - OSError if the output directory or files cannot be written.
    '''
    ## Prefer the checkout's .env when running locally. ##
    env_path = PACKAGE / '.env'
    load_dotenv(env_path if env_path.is_file() else '.env')
    ## Preserve the published CSV bytes without parsing or reformatting them. ##
    folder = PACKAGE / 'output_data'
    folder.mkdir(parents=True, exist_ok=True)
    client = ExternalClient()
    for filename in OUTPUT_FILES:
        (folder / filename).write_bytes(client.download_output_file(filename))
    return str(folder)
