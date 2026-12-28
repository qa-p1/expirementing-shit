"""Attach the CLI to the machine started in the browser, leaving the one named 'big' alone. usage: adopt2.py NAME [NAMES TO LEAVE ALONE]"""
import sys
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.state import SessionState
state.auth_provider=AuthProvider.ADC
known=set()
for s in ([] if len(sys.argv)<3 else sys.argv[2:]):
    try: known.add(state.store.get(s).endpoint)
    except Exception: pass
L=[x for x in state.client.list_assignments() if x.endpoint not in known]
if not L: print('NOTHING NEW'); raise SystemExit(1)
x=L[0]; p=x.runtime_proxy_info
state.store.add(SessionState(name=sys.argv[1],token=p.token,url=p.url,endpoint=x.endpoint,token_expires_at=p.expires_at(),variant='GPU',accelerator=getattr(x.accelerator,'value',str(x.accelerator)),machine_shape='STANDARD'))
print('ADOPTED',x.accelerator,x.endpoint[:18])
