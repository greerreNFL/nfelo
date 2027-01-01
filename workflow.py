## built-in ##
import sys

## external ##
import requests

## local ##
import nfelo


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        try:
            nfelo.fetch_nfelo()
        except (requests.RequestException, RuntimeError):
            ## Storage errors can include private URLs and response bodies. ##
            raise SystemExit('Failed to download nfelo outputs') from None
    elif sys.argv[1:] == ['report']:
        nfelo.ExternalClient().report()
    else:
        raise SystemExit('Usage: python workflow.py run|report')
