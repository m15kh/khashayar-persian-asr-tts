/* batch asr.tzf vad.onnx lang beam outdir < list of audio paths ; loads the model once */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tinyasr.h"
static void drain(tinyasr_file*f,FILE*o){const char*s;while((s=tinyasr_file_next(f)))fprintf(o,"%s\n",s);}
int main(int c,char**v){ if(c!=6)return 2; char err[512]="",p[4096],cmd[9000],a[4600],b[4600]; static float x[160000];
 tinyasr_models*m=tinyasr_load_file(v[1],v[2],err,sizeof err); if(!m){fprintf(stderr,"%s\n",err);return 1;}
 int bad=0;
 while(fgets(p,sizeof p,stdin)){ p[strcspn(p,"\n")]=0; if(strchr(p,'\''))return 3; char*n=strrchr(p,'/'); n=n?n+1:p; char id[512]; snprintf(id,sizeof id,"%s",n); char*d=strrchr(id,'.'); if(d)*d=0;
  snprintf(b,sizeof b,"%s/%s.jsonl",v[5],id); FILE*t=fopen(b,"r"); if(t){fclose(t);continue;}
  snprintf(cmd,sizeof cmd,"ffmpeg -v error -nostdin -i '%s' -ac 1 -ar 16000 -f f32le -",p); FILE*i=popen(cmd,"r");
  snprintf(a,sizeof a,"%s/%s.part",v[5],id); FILE*o=fopen(a,"w"); tinyasr_file*f=tinyasr_file_new(m,v[3],atoi(v[4]),err,sizeof err); if(!f||!o||!i){fprintf(stderr,"%s\n",err);return 1;}
  size_t k; while((k=fread(x,4,160000,i))>0){tinyasr_file_push(f,x,k);drain(f,o);} tinyasr_file_finish(f);drain(f,o);tinyasr_file_free(f);fclose(o);
  if(pclose(i)){fprintf(stderr,"decode failed %s\n",p);bad++;remove(a);} else rename(a,b);
 } tinyasr_free(m); return bad?1:0; }
