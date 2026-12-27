"""Attach the CLI to a runtime that was started in the browser. usage: adopt.py NAME"""
import sys,types
from colab_cli import client as C, state as S, auth as A
import inspect
from colab_cli.common import state
from colab_cli.auth import AuthProvider
state.auth_provider=AuthProvider.ADC
L=[a for a in state.client.list_assignments() if "L4" not in str(a.accelerator) and "NONE" not in str(a.accelerator).upper()]
if not L: print('NOTHING RUNNING'); raise SystemExit(1)
x=L[0]; p=x.runtime_proxy_info
from colab_cli.state import SessionState
state.store.add(SessionState(name=sys.argv[1],token=p.token,url=p.url,endpoint=x.endpoint,token_expires_at=p.expires_at(),variant='GPU',accelerator=getattr(x.accelerator,'value',str(x.accelerator)),machine_shape='STANDARD'))
print('ADOPTED',x.accelerator,x.endpoint[:14])
