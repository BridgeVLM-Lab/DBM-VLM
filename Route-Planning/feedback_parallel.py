"""Four independent S1 feedback workers, followed by a guarded assembly."""
from pathlib import Path
import argparse,os,shutil,subprocess,sys
HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'2.AstraUltra_Final').is_dir())
WORK=ROOT/'work/feedback';WORK.mkdir(parents=True,exist_ok=True)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--publish',action='store_true');args=parser.parse_args()
    final_marker=ROOT/'2.AstraUltra_Final/04_复现与核验/核验/feedback_complete.json'
    if final_marker.is_file():
        shutil.copy2(final_marker,WORK/'previous_feedback_complete.json');final_marker.unlink()
    processes=[];streams=[];env=os.environ.copy();env['PYTHONUTF8']='1'
    try:
        for case in ['F1','F2','F3','F4']:
            marker=WORK/'case_outputs'/case/'feedback_case_done.json'
            if marker.is_file():marker.unlink()
            stream=(WORK/f'feedback_{case}.log').open('w',encoding='utf-8');streams.append(stream)
            p=subprocess.Popen([sys.executable,'-u',str(HERE/'feedback_run.py'),'--case',case],cwd=ROOT,env=env,
                stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            processes.append((case,p));print('Started',case,p.pid,flush=True)
        codes={case:p.wait() for case,p in processes}
        if any(codes.values()):raise RuntimeError(f'Incomplete feedback workers: {codes}; inspect work/feedback logs')
        command=[sys.executable,'-u',str(HERE/'feedback_run.py'),'--assemble']
        if args.publish:command.append('--publish')
        subprocess.run(command,cwd=ROOT,env=env,check=True)
    finally:
        for stream in streams:stream.close()
if __name__=='__main__':main()
