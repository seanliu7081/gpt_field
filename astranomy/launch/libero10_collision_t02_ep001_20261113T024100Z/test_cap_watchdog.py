"""No-network fake-process integration tests for the isolated external caps."""
import importlib.util,json,os,signal,subprocess,sys,tempfile,time
from pathlib import Path

WATCHDOG=Path('/tmp/astranomy_cap_watchdog.py')
WORKER=r'''
import json,os,signal,subprocess,sys,time
from pathlib import Path
root=Path(sys.argv[1]);mode=sys.argv[2];h=root/'helper';r=root/'run'
def write(p,d):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(d));t.replace(p)
def finish():
 if r.exists():
  write(r/'summary.json',{'status':'user_stop'})
  write(r/'run_state.json',{'status':'user_stop','stage':'complete','steps':0})
 raise SystemExit(0)
def stop(*args):
 write(h/'interrupted.json',{'signal':args[0]})
 finish()
if mode in ['finalization_timeout','descendant_cleanup']:
 signal.signal(signal.SIGINT,signal.SIG_IGN);signal.signal(signal.SIGTERM,signal.SIG_IGN)
else: signal.signal(signal.SIGINT,stop)
write(h/'process.json',{'pid':os.getpid(),'starttime':int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),'pgid':os.getpgid(0),'session_id':os.getsid(0),'launched_monotonic':time.monotonic(),'launched_at_unix_s':time.time()})
if mode=='startup_timeout':time.sleep(20)
r.mkdir()
write(r/'run_state.json',{'status':'running','stage':'deciding','steps':0})
def req(w,i,complete=False):
 w.mkdir(parents=True,exist_ok=True);(w/f'request_{i:05d}.json').write_text('{}')
 (w/f'request_{i:05d}.sse').write_text('partial stream')
 if complete:
  with (w/'transport.jsonl').open('a') as f:f.write(json.dumps({'request':i,'forwarded':True,'stream_finished':True})+'\n')
if mode=='call_51':
 w1=r/'requests/wire_1';w2=r/'requests/wire_2'
 for i in range(1,26):req(w1,i,True);req(w2,i,True)
 time.sleep(.5)
 req(w2,26)
 time.sleep(20)
elif mode=='inflight_timeout':
 req(r/'requests/wire_1',1);time.sleep(20)
elif mode=='summary_before_cleanup':
 write(r/'summary.json',{'status':'success'})
 write(r/'run_state.json',{'status':'success','stage':'feedback','steps':1})
 time.sleep(.55)
 write(r/'run_state.json',{'status':'success','stage':'complete','steps':1})
 time.sleep(.3)
elif mode=='finalization_timeout':
 write(r/'summary.json',{'status':'success'})
 write(r/'run_state.json',{'status':'success','stage':'feedback','steps':1})
 time.sleep(20)
elif mode=='descendant_cleanup':
 child=subprocess.Popen([sys.executable,'-c','import signal,time;signal.signal(signal.SIGINT,signal.SIG_IGN);signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(20)'],start_new_session=True)
 write(h/'child.json',{'pid':child.pid})
 req(r/'requests/wire_1',1);time.sleep(20)
'''

def load(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return None

def is_running(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0] not in ['Z','X']
 except FileNotFoundError:return False

def test_case(mode,seconds):
 with tempfile.TemporaryDirectory(prefix='astranomy-watchdog-test-') as directory:
  root=Path(directory);h=root/'helper';h.mkdir();worker_path=root/'worker.py';worker_path.write_text(WORKER)
  worker=subprocess.Popen([sys.executable,str(worker_path),str(root),mode],start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
  # Test-only shorter cleanup grace; production file remains at 60 seconds.
  code="import importlib.util; s=importlib.util.spec_from_file_location('watch',%r);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.CLEANUP_GRACE_S=.3;m.main()" % str(WATCHDOG)
  watch=subprocess.Popen([sys.executable,'-c',code,'--run',str(root/'run'),'--helper',str(h),'--max-calls','50','--max-wall-seconds',str(seconds)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
  observed_50=False;early_finish=False;started=time.monotonic()
  try:
   while watch.poll() is None and time.monotonic()-started<5:
    state=load(h/'cap_watchdog_state.json') or {}
    if state.get('attempted_model_calls')==50:
     assert state.get('cap_trigger') is None,state
     observed_50=True
    if mode=='summary_before_cleanup' and (root/'run/summary.json').exists() and (load(root/'run/run_state.json') or {}).get('stage')!='complete':
     assert not (h/'cap_watchdog_result.json').exists(),'watchdog exited before cleanup'
    time.sleep(.02)
   out,err=watch.communicate(timeout=1)
   assert watch.returncode==0,(mode,out,err)
   result=load(h/'cap_watchdog_result.json');assert result,result
   if mode=='startup_timeout':
    assert not (root/'run').exists(),'watchdog created output during startup'
    assert result['cap_trigger']['reason']=='launch_wall_seconds_exceeded'
   elif mode=='call_51':
    assert observed_50,'did not observe uncapped 50-call state'
    assert result['attempted_model_calls']==51
    assert result['cap_trigger']['reason']=='attempted_model_calls_exceeded'
    assert result['cap_trigger']['attempted_model_calls']==51
   elif mode=='inflight_timeout':
    assert result['cap_trigger']['reason']=='launch_wall_seconds_exceeded'
    assert result['attempted_model_calls']==1 and result['model_request_in_flight']
   elif mode=='summary_before_cleanup':
    assert result['status']=='result_complete' and result['cap_trigger'] is None
    assert result['launch_elapsed_s']>=.5
   elif mode in ['finalization_timeout','descendant_cleanup']:
    assert result['status']=='cleanup_grace_escalated'
    assert result['cap_trigger']['reason']=='launch_wall_seconds_exceeded'
    assert any(s['signal']=='SIGKILL' for s in result['signals'])
   if mode=='descendant_cleanup':
    pid=load(h/'child.json')['pid']
    for _ in range(20):
     if not is_running(pid):break
     time.sleep(.02)
    assert not is_running(pid),'separate-session child leaked'
    assert any(s.get('target')==pid and s.get('signal')=='SIGKILL' for s in result['signals'])
   worker.wait(timeout=1)
   assert not (root/'run/trial').exists(),'created erroneous trial directory'
   return {'test':mode,'passed':True,'status':result['status'],'calls':result['attempted_model_calls'],'elapsed':result['launch_elapsed_s']}
  finally:
   if watch.poll() is None:watch.kill();watch.wait()
   if worker.poll() is None:worker.kill();worker.wait()
   child=load(h/'child.json')
   if child and is_running(child['pid']):os.kill(child['pid'],signal.SIGKILL)

if __name__=='__main__':
 results=[]
 for mode,limit in [('startup_timeout',.35),('call_51',3),('inflight_timeout',.35),('summary_before_cleanup',3),('finalization_timeout',.35),('descendant_cleanup',.35)]:
  item=test_case(mode,limit);results.append(item);print(json.dumps(item),flush=True)
 Path('/tmp/astranomy_watchdog_validation.json').write_text(json.dumps({'passed':True,'model_calls':0,'network_calls':0,'tests':results},indent=2)+'\n')
