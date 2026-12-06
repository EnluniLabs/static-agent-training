"""Local interactive grid playground. Full native agent runtime; loopback web UI."""
import argparse,json,threading,time,hashlib
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from .agent_s_bridge_live import LiveBridge
from .agent_s_bridge import AgentSBridge
from .agent_z_experiment import read_z_artifact

class Playground:
 def __init__(self,source=None):
  self.lock=threading.RLock();self.running=True;self.speed=2.;self.trail=[];self.events=[];self.error=None;self.source=source;self.load()
 def load(self):
  source=self.source
  if source is None:
   run=Path(Path('runs/AGENT_S_BRIDGE_2D_CURRENT_RUN.txt').read_text().strip());source=run/'best-population.json.gz'
  data=read_z_artifact(source);generation=None
  if 'members' in data:generation=data['members'][0].get('generation');data=data['members'][0]['individual']
  self.model=AgentSBridge.from_data(data);self.generation=generation;self.source_path=str(source.resolve());self.source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
  old=getattr(self,'live',None);self.live=LiveBridge(self.model,start=24,goal=None,seed=11,rate=.05,continuous=True)
  if old:old.close()
  self.trail=[24];self.events=[];self.error=None
 def snapshot(self):
  s=self.live.state();s.update(running=self.running,speed=self.speed,trail=self.trail[-150:],events=self.events[-12:],generation=self.generation,source=self.source_path,native=True,learning='input-evidence',error=self.error,bridge_pairs=len(self.model.ids),bank_pairs=[len(p.ids) for p in self.model.parents]);return s
 def step(self):
  events=self.live.step()
  if events:
   self.events.extend(events);self.events=self.events[-40:];point=self.live.state()['position']
   if not self.trail or self.trail[-1]!=point:self.trail.append(point)
   self.trail=self.trail[-150:]
 def worker(self):
  deadline=time.monotonic()
  while True:
   try:
    with self.lock:
     if self.running and time.monotonic()>=deadline:self.step();deadline=time.monotonic()+1/self.speed
   except Exception as e:
    with self.lock:self.error=str(e);self.running=False
   time.sleep(.015)

class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def send(self,data,kind='application/json',status=200,download=None):
  raw=data if isinstance(data,bytes) else json.dumps(data).encode();self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(raw)));self.send_header('Cache-Control','no-store')
  if download:self.send_header('Content-Disposition',f'attachment; filename="{download}"')
  self.end_headers();self.wfile.write(raw)
 def do_GET(self):
  try:
   if self.path=='/':return self.send(Path(__file__).with_name('agent_s_grid_playground.html').read_bytes(),'text/html; charset=utf-8')
   if self.path=='/api/state':
    with self.server.play.lock:return self.send(self.server.play.snapshot())
   if self.path=='/api/export':
    with self.server.play.lock:return self.send(self.server.play.live.adapted_model().to_data(),download='agent-s-bridge-live-adapted.json')
   self.send({'error':'Not found'},status=404)
  except Exception as e:self.send({'error':str(e)},status=500)
 def do_POST(self):
  try:
   length=int(self.headers.get('Content-Length','0'))
   if not 0<=length<=4096:return self.send({'error':'Invalid request length'},status=400)
   data=json.loads(self.rfile.read(length) or b'{}');p=self.server.play
   with p.lock:
    if self.path=='/api/goal':p.live.set_goal(data['cell'])
    elif self.path=='/api/remove-goal':p.live.set_goal(None)
    elif self.path=='/api/position':p.live.set_position(data['cell']);p.trail=[data['cell']]
    elif self.path=='/api/play':p.running=bool(data['running'])
    elif self.path=='/api/speed':
     speed=float(data['speed'])
     if not 1<=speed<=30:raise ValueError('Speed must be 1..30')
     p.speed=speed
    elif self.path=='/api/step':p.running=False;p.step()
    elif self.path=='/api/retry':p.live.set_position(24);p.live.set_goal(p.live.goal);p.trail=[24];p.running=True
    elif self.path=='/api/reload':p.load()
    else:return self.send({'error':'Not found'},status=404)
    self.send(p.snapshot())
  except (ValueError,KeyError,TypeError) as e:self.send({'error':str(e)},status=400)
  except Exception as e:self.send({'error':str(e)},status=500)

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--port',type=int,default=8767);ap.add_argument('--candidate',type=Path);args=ap.parse_args();play=Playground(args.candidate);server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler);server.play=play;threading.Thread(target=play.worker,daemon=True).start();print(f'Native grid playground http://localhost:{args.port} | generation {play.generation} | lifetime learning ON',flush=True)
 try:server.serve_forever()
 finally:server.server_close();play.live.close()
if __name__=='__main__':main()
