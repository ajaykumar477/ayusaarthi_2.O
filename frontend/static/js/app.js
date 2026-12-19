const chat = document.getElementById('chat');
const form = document.getElementById('chatForm');
const question = document.getElementById('question');
const trace = document.getElementById('trace');
const sourceUsed = document.getElementById('sourceUsed');
const language = document.getElementById('language');
const askButton = form.querySelector('.send-btn');
const attachmentChip = document.getElementById('attachmentChip');

function escapeHtml(s=''){return s.replace(/[&<>'"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));}
function formatMarkdown(s=''){
  const lines=escapeHtml(s).split(/\r?\n/);
  const html=[];
  let listType=null;
  let tableRows=[];
  let inTable=false;
  const closeList=()=>{if(listType){html.push(`</${listType}>`);listType=null;}};
  const closeTable=()=>{
    if(!inTable) return;
    const rows=tableRows.filter(row=>row.trim() && !/^\s*\|?\s*:?-{3,}/.test(row));
    if(rows.length){
      const cells=row=>row.replace(/^\s*\|/,'').replace(/\|\s*$/,'').split('|').map(cell=>cell.trim());
      const head=cells(rows[0]);
      html.push(`<table><thead><tr>${head.map(cell=>`<th>${cell}</th>`).join('')}</tr></thead><tbody>`);
      rows.slice(1).forEach(row=>html.push(`<tr>${cells(row).map(cell=>`<td>${cell}</td>`).join('')}</tr>`));
      html.push('</tbody></table>');
    }
    tableRows=[]; inTable=false;
  };
  for(const line of lines){
    if(/^\s*\|.*\|\s*$/.test(line)){
      closeList();
      inTable=true;
      tableRows.push(line);
      continue;
    }
    closeTable();
    const heading=line.match(/^(#{1,3})\s+(.+)$/);
    const bullet=line.match(/^\s*[-*]\s+(.+)$/);
    const numbered=line.match(/^\s*\d+\.\s+(.+)$/);
    if(!line.trim()){closeList(); continue;}
    if(heading){closeList(); html.push(`<h${heading[1].length}>${heading[2]}</h${heading[1].length}>`); continue;}
    if(bullet || numbered){
      const type=bullet?'ul':'ol';
      if(listType!==type){closeList(); html.push(`<${type}>`); listType=type;}
      html.push(`<li>${(bullet||numbered)[1]}</li>`);
      continue;
    }
    closeList();
    html.push(`<p>${line}</p>`);
  }
  closeList();
  closeTable();
  return html.join('')
    .replace(/\*\*(.+?)\*\*/g,'<strong>$1</strong>')
    .replace(/__(.+?)__/g,'<strong>$1</strong>')
    .replace(/\*([^*]+)\*/g,'<em>$1</em>')
    .replace(/_([^_]+)_/g,'<em>$1</em>')
    .replace(/`([^`]+)`/g,'<code>$1</code>')
    .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g,'<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
}
function displaySource(source=''){
  if(source==='private_kb') return 'Private knowledge base';
  if(source==='web_search') return 'External web search';
  if(source==='direct') return 'Direct response';
  return source.replaceAll('_',' ');
}
let lastFollowUpKey='';
function suggestedFollowUps(prompt=''){
  const q=prompt.toLowerCase();
  let hash=0;
  for(let i=0;i<prompt.length;i++) hash=(hash*31+prompt.charCodeAt(i))>>>0;
  const choose=(options)=>{
    const start=hash%options.length;
    const selected=[0,1,2].map(offset=>options[(start+offset)%options.length]);
    const key=selected.join('|');
    if(key===lastFollowUpKey){
      selected.push(selected.shift());
    }
    lastFollowUpKey=selected.join('|');
    return selected;
  };
  if(/\b(patent|invention|prior art|claims?|filing|application|specification)\b/.test(q)){
    return choose([
      'What documents and specifications are required for this patent process in India?',
      'What are the key deadlines and official fees for this patent process?',
      'How can I check whether an invention has prior art before filing?',
      'What makes an invention patentable under Indian law?',
      'How should the patent claims be drafted and supported?',
      'What happens after a patent application is filed in India?'
    ]);
  }else if(/\b(trademark|trade mark|brand|logo|mark)\b/.test(q)){
    return choose([
      'How can I register this trademark in India?',
      'What is the difference between trademark infringement and passing off?',
      'How long does trademark registration protection last?',
      'How should I search for conflicting trademarks before applying?',
      'What evidence is needed to oppose a trademark application?',
      'Can a registered trademark be licensed or assigned?'
    ]);
  }else if(/\b(geographical indication|gi|regional|product origin)\b/.test(q)){
    return choose([
      'What are the requirements to register a geographical indication in India?',
      'Who can apply for geographical indication registration?',
      'How is a geographical indication protected against misuse?',
      'What documents are needed for a geographical indication application?',
      'How long does geographical indication registration remain valid?',
      'Can a geographical indication be licensed to another business?'
    ]);
  }else if(/\b(ayush|ayurvedic|traditional knowledge|tkdl|herbal|medicinal)\b/.test(q)){
    return choose([
      'How does TKDL help prevent wrongful patents on traditional knowledge?',
      'What protections apply to an Ayurvedic or herbal product in India?',
      'What evidence is useful when documenting traditional knowledge?',
      'How can traditional knowledge be recorded for defensive protection?',
      'What approvals may an AYUSH product need before commercialization?',
      'How can an Ayurvedic formulation be protected from copying?'
    ]);
  }else if(/\b(license|licence|licensing|royalt|agreement|assignment)\b/.test(q)){
    return choose([
      'What clauses should an India-focused intellectual property licence include?',
      'What is the difference between an IP licence and an assignment?',
      'How are royalties and usage restrictions usually documented?',
      'What rights should be included in an IP licensing agreement?',
      'How can an intellectual property assignment be recorded in India?',
      'What are common risks in an intellectual property licence?'
    ]);
  }else if(/\b(infring|dispute|notice|litigation|lawsuit|enforce)\b/.test(q)){
    return choose([
      'What evidence is useful to support an intellectual property infringement claim?',
      'What steps should be taken before sending an infringement notice?',
      'What remedies may be available for intellectual property infringement in India?',
      'How can infringement be distinguished from legitimate use?',
      'What information should an infringement notice contain?',
      'When should an intellectual property dispute be taken to court?'
    ]);
  }
  return choose([
    `What are the key requirements related to "${prompt}" in India?`,
    `What documents or evidence are needed for "${prompt}"?`,
    `What are the important deadlines or risks related to "${prompt}"?`,
    `Which Indian authority handles matters related to "${prompt}"?`,
    `What practical steps should be taken next for "${prompt}"?`,
    `What common mistakes should be avoided regarding "${prompt}"?`
  ]);
}
function addFollowUps(wrap, prompt){
  const suggestions=suggestedFollowUps(prompt);
  if(!suggestions.length) return;
  const section=document.createElement('div');
  section.className='follow-up-suggestions';
  section.innerHTML=`<div class="follow-up-title">Continue exploring</div><div class="follow-up-list">${suggestions.map(text=>`<button type="button" class="follow-up-question">${escapeHtml(text)}</button>`).join('')}</div>`;
  section.querySelectorAll('.follow-up-question').forEach(button=>{
    button.addEventListener('click',()=>askAgent(button.textContent));
  });
  wrap.querySelector('.bubble').appendChild(section);
}
function addMessage(role, text, source='', citations=[], attachmentName=''){
  const wrap=document.createElement('div'); wrap.className=`message ${role}`;
  const citeHtml=citations.length?`<details class="citations"><summary>Knowledge sources (${citations.length})</summary><div class="citation-list">${citations.map(c=>{
    const title=escapeHtml(c.title||'Knowledge base document');
    const link=c.url?`<a class="source-document" href="${escapeHtml(c.url)}" target="_blank" rel="noopener noreferrer">${title} ↗</a>`:`<strong class="source-document">${title}</strong>`;
    const meta=[c.section,c.domain].filter(Boolean).map(escapeHtml).join(' · ');
    return `<article class="citation-card"><div class="source-card-head"><span class="source-icon">▤</span><div>${link}${meta?`<small class="source-meta">${meta}</small>`:''}</div></div></article>`;
  }).join('')}</div></details>`:'';
  const body=role==='assistant'?`<div class="md">${formatMarkdown(text)}</div>`:escapeHtml(text);
  const attachmentHtml=attachmentName?`<div class="message-attachment"><span aria-hidden="true">📎</span><span>${escapeHtml(attachmentName)}</span></div>`:'';
  wrap.innerHTML=`<div class="avatar">AI</div><div class="bubble">${body}${attachmentHtml}${source?`<div class="answer-source">Source: ${escapeHtml(displaySource(source))}</div>`:''}${citeHtml}${role==='assistant'&&text?`<button class="copy-answer" type="button">Copy answer</button>`:''}</div>`;
  const copy=wrap.querySelector('.copy-answer');
  if(copy) copy.addEventListener('click',()=>navigator.clipboard.writeText(text).then(()=>{copy.textContent='Copied';setTimeout(()=>copy.textContent='Copy answer',1600);}).catch(()=>{copy.textContent='Copy unavailable';}));
  chat.appendChild(wrap); chat.scrollTop=chat.scrollHeight;
  return wrap;
}
function renderTrace(items=[]){trace.innerHTML=items.length?items.map(x=>`<div class="trace-item">${escapeHtml(x)}</div>`).join(''):'<div class="empty">No trace.</div>';}
async function askAgent(q){
  const attachedFile=quickFile.files[0];
  addMessage('user',q,'',[],attachedFile ? attachedFile.name : ''); question.value=''; renderTrace(['Running LangGraph workflow...']); sourceUsed.textContent='Running';
  const btn=askButton; btn.disabled=true;
  const waiting=addMessage('assistant','Searching the indexed knowledge base…');
  try{
    const fd=new FormData();
    fd.append('question',q);
    fd.append('language',language.value);
    if(attachedFile) fd.append('file',attachedFile);
    const res=await fetch('/api/chat',{method:'POST',body:fd});
    const data=await res.json();
    if(!res.ok){
      const message=data.detail||'Request failed';
      throw new Error(res.status===503?`Service temporarily unavailable: ${message}`:message);
    }
    waiting.remove();
    const answerMessage=addMessage('assistant',data.answer,data.source_used,data.citations||[]);
    addFollowUps(answerMessage,q);
    const callSummary=`LLM API calls: ${data.llm_calls||0} (source refinement: ${data.source_refinement_calls||0})`;
    renderTrace([...(data.trace||[]),callSummary]);
    sourceUsed.textContent=`${displaySource(data.source_used)} · ${data.llm_calls||0} LLM calls`;
  }catch(e){addMessage('assistant',`Error: ${e.message}`); renderTrace(['Request failed']); sourceUsed.textContent='Error';}
  finally{
    if(waiting.isConnected) waiting.remove();
    if(attachedFile){
      quickFile.value='';
      attachmentChip.classList.add('hidden');
      attachmentChip.textContent='';
    }
    updateComposerState();
  }
}
function updateComposerState(){
  askButton.disabled=question.value.trim().length<2;
}
form.addEventListener('submit',e=>{
  e.preventDefault();
  const q=question.value.trim();
  if(q.length>=2 && !askButton.disabled) askAgent(q);
});
question.addEventListener('input',updateComposerState);
question.addEventListener('keydown',e=>{
  if(e.key==='Enter' && !e.shiftKey){
    e.preventDefault();
    form.requestSubmit();
  }
});
document.querySelectorAll('.example').forEach(b=>{
  b.addEventListener('click',()=>{
    const prompt=b.querySelector('span')?.textContent.trim() || b.textContent.trim();
    askAgent(prompt);
  });
});

try{
  const saved=localStorage.getItem('ayusaarthi_lang');
  if(saved) language.value=saved;
  language.addEventListener('change',()=>localStorage.setItem('ayusaarthi_lang',language.value));
}catch(_){}

const modal=document.getElementById('uploadModal');
document.getElementById('openUpload').onclick=()=>modal.classList.remove('hidden');
const quickFile=document.getElementById('quickFile');
const fileInput=document.getElementById('fileInput');
document.getElementById('attachButton').onclick=()=>quickFile.click();
quickFile.onchange=()=>{
  const file=quickFile.files[0];
  if(!file) return;
  attachmentChip.innerHTML=`<span aria-hidden="true">📎</span><span title="${escapeHtml(file.name)}">${escapeHtml(file.name)}</span><button type="button" aria-label="Remove attachment">×</button>`;
  attachmentChip.classList.remove('hidden');
  attachmentChip.querySelector('button').onclick=()=>{
    quickFile.value='';
    attachmentChip.classList.add('hidden');
    attachmentChip.textContent='';
    updateComposerState();
  };
};
document.getElementById('closeUpload').onclick=()=>modal.classList.add('hidden');
document.getElementById('newChat').onclick=()=>window.location.reload();
document.getElementById('uploadBtn').onclick=async()=>{
  const file=fileInput.files[0]; const key=document.getElementById('adminKey').value; const status=document.getElementById('uploadStatus');
  if(!file){status.textContent='Choose a file first.'; return;}
  status.textContent='Indexing document...'; const fd=new FormData(); fd.append('file',file);
  const button=document.getElementById('uploadBtn'); button.disabled=true;
  try{const r=await fetch('/api/ingest',{method:'POST',headers:{'X-Admin-Key':key},body:fd}); const d=await r.json(); if(!r.ok) throw new Error(d.detail||'Upload failed'); status.textContent=`Indexed ${d.file}: ${d.chunks} chunks.`;}catch(e){status.textContent=`Error: ${e.message}`;}finally{button.disabled=false;}
};

const scrollBottom=document.getElementById('scrollBottom');
chat.addEventListener('scroll',()=>{
  const atBottom=chat.scrollHeight-chat.scrollTop-chat.clientHeight<80;
  scrollBottom.classList.toggle('hidden',atBottom);
});
scrollBottom.onclick=()=>chat.scrollTo({top:chat.scrollHeight,behavior:'smooth'});
updateComposerState();
