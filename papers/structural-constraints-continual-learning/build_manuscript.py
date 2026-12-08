"""Generate LaTeX from the restricted Markdown manuscript; no external converter needed."""
from pathlib import Path
import re,json
root=Path(__file__).resolve().parent
text=(root/'manuscript.md').read_text();refs=json.loads((root/'references.json').read_text());keys={x['key'] for x in refs}
def esc(s):
 table={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
 return ''.join(table.get(c,c) for c in s)
def inline(s):
 tokens=[]
 def save(value):tokens.append(value);return f'ZZTOKEN{len(tokens)-1}ZZ'
 s=re.sub(r'\$([^$]+)\$',lambda m:save('$'+m[1]+'$'),s)
 def cite(m):
  names=[x.strip().lstrip('@') for x in m[1].split(';')]
  if set(names)-keys:raise ValueError('Unknown citations '+str(names))
  return save(r'\cite{'+','.join(names)+'}')
 s=re.sub(r'\[(@[^\]]+)\]',cite,s)
 s=re.sub(r'\*\*(.+?)\*\*',lambda m:save(r'\textbf{'+inline(m[1])+'}'),s)
 s=esc(s)
 for i,v in enumerate(tokens):s=s.replace(f'ZZTOKEN{i}ZZ',v)
 return s
lines=text.splitlines();title=lines[0][2:];abstract=next(l for l in lines if l.startswith('**Abstract.**'))[len('**Abstract.** '):]
out=[r'\documentclass[11pt]{article}',r'\usepackage[margin=1in]{geometry}',r'\usepackage[T1]{fontenc}',r'\usepackage[utf8]{inputenc}',r'\usepackage{amsmath,amssymb,booktabs,graphicx}',r'\usepackage[hidelinks]{hyperref}',r'\usepackage{microtype}',r'\usepackage{tikz}',r'\usetikzlibrary{arrows.meta,quotes}',r'\setlength{\emergencystretch}{3em}',r'\title{'+esc(title)+'}',r'\author{Ryan MacDonald\\Enluni Labs}',r'\date{Working manuscript, December 6, 2026, version 0.2}',r'\begin{document}',r'\maketitle',r'\begin{abstract}',inline(abstract),r'\end{abstract}']
i=next(i for i,l in enumerate(lines) if l.startswith('## '))
while i<len(lines):
 l=lines[i]
 if l=='<!-- architecture-diagram -->':
  out.append(r'\input{architecture.tex}');i+=1;continue
 if l=='$$':
  j=lines.index('$$',i+1);out.extend([r'\[','\n'.join(lines[i+1:j]),r'\]']);i=j+1;continue
 if l.startswith('## '):out.append(r'\section{'+inline(re.sub(r'^\d+\.\s*','',l[3:]))+'}');i+=1;continue
 if l.startswith('### '):out.append(r'\subsection{'+inline(re.sub(r'^\d+(?:\.\d+)*\s+','',l[4:]))+'}');i+=1;continue
 image=re.fullmatch(r'!\[(.*)\]\((.*)\)',l)
 if image:
  out.extend([r'\begin{figure}[tbp]',r'\centering',r'\includegraphics[width=\linewidth]{'+image[2].replace('.png','.pdf')+'}',r'\caption{'+inline(image[1])+'}',r'\end{figure}']);i+=1;continue
 if l.startswith('|'):
  rows=[]
  while i<len(lines) and lines[i].startswith('|'):
   row=[v.strip() for v in lines[i].strip('|').split('|')]
   if not all(re.fullmatch(r'[-:]+',v) for v in row):rows.append(row)
   i+=1
  out.extend([r'\begin{table}[tbp]',r'\centering',r'\small',r'\resizebox{\linewidth}{!}{%',r'\begin{tabular}{'+'l'+'r'*(len(rows[0])-1)+'}',r'\toprule'])
  for n,row in enumerate(rows):
   out.append(' & '.join(inline(v) for v in row)+r' \\')
   if n==0:out.append(r'\midrule')
  out.extend([r'\bottomrule',r'\end{tabular}}',r'\end{table}']);continue
 if not l:out.append('');i+=1;continue
 out.append(inline(l));i+=1
out.extend([r'\begin{thebibliography}{99}'])
for ref in refs:
 out.append(r'\bibitem{'+ref['key']+'} '+esc(ref['authors'])+'. '+r'\emph{'+esc(ref['title'])+'}. '+esc(ref['venue'])+', '+ref['year']+'. '+(r'\url{'+ref['url']+'}.' if ref['url'] else 'Repository preprint.'))
out.extend([r'\end{thebibliography}',r'\end{document}']);(root/'main.tex').write_text('\n'.join(out)+'\n')
# A numbered-citation reading copy uses ordinary Markdown links.
reader=text
for match in list(re.finditer(r'\[(@[^\]]+)\]',text))[::-1]:
 names=[v.strip().lstrip('@') for v in match[1].split(';')];value='['+', '.join(str(next(i+1 for i,r in enumerate(refs) if r['key']==k)) for k in names)+']';reader=reader[:match.start()]+value+reader[match.end():]
reader+='\n\n'+(root/'references.md').read_text().replace('# References','## References',1);(root/'draft.md').write_text(reader)
print('Generated main.tex and draft.md')
