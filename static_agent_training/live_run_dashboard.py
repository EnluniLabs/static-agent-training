"""Read-only, dependency-free live statistics for the current S+ run.
Run: .venv/bin/python -m static_agent_training.live_run_dashboard --port 8768
"""
import argparse,json,os,time,threading,statistics
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

ROOT=Path(__file__).resolve().parents[1]
class Snapshot:
 def __init__(self,root):self.root=root;self.lock=threading.Lock();self.at=0;self.value=None
 def get(self):
  with self.lock:
   if self.value is not None and time.monotonic()-self.at<2:return self.value
   pointer=self.root/'runs/LIVE_DASHBOARD_CURRENT_RUN.txt'
   if not pointer.exists():pointer=self.root/'runs/SPLUS_FULL_BUILD_001_BRIDGE_CURRENT_RUN.txt'
   run=Path(pointer.read_text().strip())
   if not run.is_absolute():run=self.root/run
   run=run.resolve();run.relative_to((self.root/'runs').resolve())
   report=json.loads((run/'report.json').read_text());history=json.loads((run/'history.json').read_text());latest=history[-1] if history else {};config=report['config']
   key='held_out_after_lifetime' if 'held_out_after_lifetime' in latest else 'held_out';best=max(history,key=lambda row:row.get(key,0)) if history else {}
   timing=[]
   for file in sorted((run/'timings').glob('*.json'))[-10:]:
    try:timing.append(json.loads(file.read_text())['total_seconds'])
    except (ValueError,KeyError,OSError):pass
   pace=statistics.mean(timing) if timing else None
   alive=False
   try:os.kill(report['pid'],0);alive=True
   except (ProcessLookupError,KeyError):pass
   age=time.time()-(run/'history.json').stat().st_mtime if history else None
   self.value=dict(run=run.name,status=report['status'],process_alive=alive,config=config,latest=latest,best=dict(generation=best.get('generation'),score=best.get(key)),history=history,seconds_per_generation=pace,remaining_seconds=(config['generations']-latest.get('generation',0))*pace if pace and report['status']=='running' else None,history_age_seconds=age,updated=time.time(),display_score=key)
   self.at=time.monotonic();return self.value

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--port',type=int,default=8768);args=parser.parse_args();snapshot=Snapshot(ROOT);html=Path(__file__).with_name('web')/'live_run_dashboard.html'
 class Handler(BaseHTTPRequestHandler):
  def log_message(self,*args):pass
  def do_GET(self):
   path=self.path.split('?')[0]
   if path not in ('/','/api/stats','/favicon.ico'):self.send_error(404);return
   if path=='/favicon.ico':self.send_response(204);self.end_headers();return
   try:body=json.dumps(snapshot.get()).encode() if path=='/api/stats' else html.read_bytes();code=200
   except (OSError,ValueError,KeyError) as error:body=json.dumps(dict(error=str(error))).encode();code=503
   self.send_response(code);self.send_header('Content-Type','application/json' if path=='/api/stats' or code!=200 else 'text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
 print(f'Live run dashboard: http://localhost:{args.port}',flush=True)
 ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
if __name__=='__main__':main()
