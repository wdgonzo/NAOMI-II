"""Rent one machine by the Colab CLI's own client:  python colab/rent.py NAME GPU [REQUEST]

``colab new`` forgets under which number it asked. When Google takes longer than the CLI waits, the machine comes after all, costs, and nobody knows whose it is (2026-12-29, twice).
Here the number is kept, and it is asked again and again whether the machine has come. REQUEST: the number of an earlier request, to take over what came of it."""
import sys
import time
import uuid

import requests
from colab_cli.client import Accelerator, Assignment, ColabRequestError, Shape, Variant
from colab_cli.common import state
from colab_cli.state import SessionState

name, gpu, asked = sys.argv[1], sys.argv[2], uuid.UUID(sys.argv[3]) if len(sys.argv) > 3 else uuid.uuid4()
print(f"request {asked} for a {gpu}", flush=True)
client, what = state.client, (asked, Variant.GPU, Accelerator(gpu), None)
END, sent, refused = time.time() + 900, len(sys.argv) > 3, 0
while time.time() < END:
    try:
        got = client._get_assignment(*what)
    except (ColabRequestError, requests.exceptions.RequestException) as e:
        print("asking failed:", type(e).__name__, flush=True)
        time.sleep(15)
        continue
    if isinstance(got, Assignment):
        info = got.runtime_proxy_info
        state.store.add(SessionState(name=name, token=info.token, url=info.url, endpoint=got.endpoint, token_expires_at=info.expires_at(), variant="GPU", accelerator=gpu, machine_shape=Shape.STANDARD.name))
        print(f"{name} is {got.endpoint}", flush=True)
        sys.exit(0)
    if refused:                                                 # none to be had, and none came after all
        break
    if not sent:
        sent = True
        try:
            client._post_assignment(asked, got.token, *what[1:])
        except ColabRequestError as e:
            print("refused:", str(e)[:120], flush=True)
            refused = 1
        except requests.exceptions.RequestException as e:
            print("no answer yet:", type(e).__name__, flush=True)
    time.sleep(10)
print("no machine", flush=True)
sys.exit(1)
