## built-in ##
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

## external ##
import requests


PACKAGE = Path(__file__).resolve().parent.parent
ATTEMPTS = 3
RETRYABLE = {408, 429, 500, 502, 503, 504}


class ExternalClient:
    '''Download public nfelo outputs and report their publication.'''

    def download_output_file(self, filename: str) -> bytes:
        '''
        Fetch one public CSV from the configured storage location.

        Parameters:
        - filename: Name of a file in OUTPUT_FILES.

        Returns:
        - The original CSV bytes.

        Raises:
        - ValueError if the filename is outside the public output list.
        - RuntimeError if storage settings are invalid or the download fails.
        - requests.RequestException if the request cannot complete.
        '''
        ## scripts owns the list of files eligible for publication. ##
        from .scripts import OUTPUT_FILES
        if filename not in OUTPUT_FILES:
            raise ValueError(f'Unknown nfelo output file: {filename}')
        ## Only the download step has storage credentials. ##
        url = os.environ.get('STORAGE_URL', '').strip().rstrip('/')
        key = os.environ.get('STORAGE_KEY', '').strip()
        location = os.environ.get('NFELO_STORAGE_PATH', '').strip().strip('/')
        if not url or not key:
            raise RuntimeError('STORAGE_URL and STORAGE_KEY are required to fetch nfelo outputs')
        if '/' not in location:
            raise RuntimeError('NFELO_STORAGE_PATH must include a bucket and a prefix')
        ## Encode each segment separately to preserve nested storage paths. ##
        object_path = '/'.join(quote(part, safe='') for part in location.split('/') + [filename])
        response = requests.get(
            f'{url}/storage/v1/object/{object_path}',
            headers={'apikey': key, 'Authorization': f'Bearer {key}'},
            timeout=(10, 120),
        )
        if response.status_code != 200:
            raise RuntimeError(f'Failed to download {filename} ({response.status_code})')
        return response.content

    def report(self) -> None:
        '''
        Report the published revision after a push or an unchanged check.

        Parameters:
        - None. Reads REPORT_URL and REPORT_TOKEN from the environment.

        Returns:
        - None on a successful response.

        Raises:
        - subprocess.CalledProcessError if Git cannot resolve HEAD.
        - SystemExit if configuration is missing or the report fails.
        '''
        url = os.environ.get('REPORT_URL')
        token = os.environ.get('REPORT_TOKEN')
        if not url or not token:
            raise SystemExit('REPORT_URL and REPORT_TOKEN are required')
        ## The receiver may have stored the report before returning 503. Retry it unchanged. ##
        body = {
            'source': 'nfelo',
            'version': self.published_version(),
            'checkedAt': datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
        }
        for attempt in range(1, ATTEMPTS + 1):
            try:
                response = requests.post(
                    url,
                    json=body,
                    headers={'Authorization': f'Bearer {token}', 'Accept': 'application/json'},
                    timeout=30,
                    allow_redirects=False,
                )
            except requests.RequestException:
                print(f'report request failed ({attempt}/{ATTEMPTS})')
                if attempt == ATTEMPTS:
                    raise SystemExit(1) from None
            else:
                status = response.status_code
                if status == 200:
                    print(f'report 200 {self.disposition(response)}'.rstrip())
                    return
                print(f'report failed {status} ({attempt}/{ATTEMPTS})')
                if status not in RETRYABLE or attempt == ATTEMPTS:
                    raise SystemExit(1)
            time.sleep(2 * attempt)

    @staticmethod
    def published_version() -> str:
        '''
        Resolve the revision in the checkout that contains this package.

        Parameters:
        - None.

        Returns:
        - The commit SHA at HEAD.

        Raises:
        - subprocess.CalledProcessError if Git cannot resolve HEAD.
        '''
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=PACKAGE, text=True
        ).strip()

    @staticmethod
    def disposition(response: requests.Response) -> str:
        '''
        Read the optional disposition without logging the response body.

        Parameters:
        - response: Successful report response.

        Returns:
        - The disposition string, or an empty string if unavailable.
        '''
        try:
            body = response.json()
        except ValueError:
            return ''
        value = body.get('disposition') if isinstance(body, dict) else None
        return value if isinstance(value, str) else ''
