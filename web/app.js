const $=s=>document.querySelector(s);
let session='',token='',busy=false;
const history=$('#messages');
history.tabIndex=0;history.setAttribute('aria-label','История диалога');
const jump=document.createElement('button');jump.type='button';jump.className='jump-bottom';
jump.textContent='В конец ↓';jump.setAttribute('aria-label','Прокрутить к последнему сообщению');jump.hidden=true;
$('main').insertBefore(jump,$('footer'));
function updateJump(){jump.hidden=history.scrollHeight-history.scrollTop-history.clientHeight<70;}
function scrollToMessage(el){
  history.scrollTop+=el.getBoundingClientRect().top-history.getBoundingClientRect().top-16;
  updateJump();
}
jump.addEventListener('click',()=>{history.scrollTop=history.scrollHeight;updateJump();});
history.addEventListener('scroll',updateJump,{passive:true});
window.addEventListener('resize',updateJump);

function message(role,text){
  $('.welcome')?.remove();
  const el=document.createElement('article');el.className='message '+role;
  const label=document.createElement('strong');label.className='speaker';label.textContent=role==='user'?'ВЫ':'АГЕНТ';
  const content=document.createElement('div');content.className='content';content.textContent=text;
  el.append(label,content);history.append(el);history.scrollTop=history.scrollHeight;updateJump();
  if(role==='user')editable(el,content,text);
  return el;
}

// 5) The question stays editable: fix a typo and resend instead of retyping.
function editable(el,content,text){
  content.tabIndex=0;content.title='Нажмите, чтобы изменить вопрос и отправить заново';
  content.addEventListener('click',()=>{
    if(busy||el.querySelector('textarea'))return;
    const box=document.createElement('textarea');box.value=content.textContent;box.rows=2;box.maxLength=8000;
    const bar=document.createElement('div');bar.className='edit-bar';
    const again=document.createElement('button');again.type='button';again.textContent='Отправить изменённый';
    const cancel=document.createElement('button');cancel.type='button';cancel.className='outline';cancel.textContent='Отмена';
    bar.append(again,cancel);content.replaceChildren(box,bar);box.focus();box.setSelectionRange(box.value.length,box.value.length);
    function closeEditor(){
      content.textContent=text;
      content.focus();
    }
    cancel.onclick=event=>{event.stopPropagation();closeEditor();};
    box.addEventListener('keydown',event=>{
      if(event.key==='Escape'){event.preventDefault();closeEditor();}
    });
    again.onclick=event=>{
      event.stopPropagation();
      const value=box.value.trim();if(busy||!value)return;
      // Close the editor before sending, so the resend cannot be clicked twice.
      closeEditor();
      send(value);
    };
  });
}

function facts(el,items){
  const matches=(items||[]).filter(e=>e.event==='tool_call'&&e.result?.ok&&e.result.data?.counts&&e.result.data?.resource);
  const data=matches.at(-1)?.result.data;
  if(!data)return;
  const box=document.createElement('section');box.className='facts';box.setAttribute('aria-label','Статистика прочитанного фрагмента');
  const heading=document.createElement('div');heading.className='facts-heading';heading.textContent='ПРОЧИТАННЫЙ ФРАГМЕНТ';
  const title=document.createElement('div');title.className='facts-title';title.textContent=data.resource.title;
  const metrics=document.createElement('dl');metrics.className='metrics';
  for(const [label,value] of [['Вершин',data.counts.node_occurrences],['Связей',data.counts.edge_occurrences],['Глубина',data.requested_depth]]){
    const group=document.createElement('div'),dt=document.createElement('dt'),dd=document.createElement('dd');
    dt.textContent=label;dd.textContent=String(value);group.append(dt,dd);metrics.append(group);
  }
  const scope=document.createElement('p');scope.className='scope';
  scope.textContent=(data.source==='saved_snapshot'?'Сохранённый снимок':data.source==='live_api'?'Живой API':data.source)+' · Статистика чтения, не подтверждение вывода модели';
  box.append(heading,title,metrics,scope);el.append(box);
}

function events(el,items){
  const calls=(items||[]).filter(e=>e.event==='tool_call');
  const steps=(items||[]).filter(e=>e.event==='model_turn'&&typeof e.replayed==='boolean');
  const selection=(items||[]).find(e=>e.event==='wire_selection');
  if(!calls.length&&!steps.length&&!selection)return;
  const log=document.createElement('section');log.className='tool-log';
  if(steps.length){
    const playback=document.createElement('p');playback.className='tool-heading';
    playback.textContent=`Воспроизведено шагов модели: ${steps.filter(e=>e.replayed).length} из ${steps.length}`;
    log.append(playback);
  }
  if(selection){
    const chosen=document.createElement('p');chosen.className='tool-heading';
    chosen.textContent='Модель выбрала марку '+selection.grade;
    log.append(chosen);
  }
  if(calls.length){
    const failed=calls.filter(e=>!e.result?.ok).length;
    const heading=document.createElement('p');heading.className='tool-heading';
    heading.textContent=`Вызовы инструментов: ${calls.length-failed} успешно`+(failed?`, ${failed} с ошибкой`:'');log.append(heading);
  }
  const names={list_inforesources:'Поиск ресурса',list_fund_resources:'Поиск в «Моём Фонде»',search_fund_content:'Поиск по содержимому «Моего Фонда»',get_inforesource:'Чтение корня',get_subgraph:'Чтение фрагмента',count_graph:'Подсчёт фрагмента',create_folder:'Создание папки',delete_folder:'Удаление папки в корзину',search_inforesource:'Поиск внутри ресурса',compare_node_children:'Пересечение двух списков',rank_records_by_percentage:'Рейтинг по процентному содержанию',analyze_gas_composition:'Анализ составов технологических газов'};
  names.read_export_node='Чтение найденной записи';
  for(const item of calls){
    const d=document.createElement('details'),s=document.createElement('summary'),p=document.createElement('pre');
    d.className=item.result?.ok?'tool-ok':'tool-error';
    s.textContent=(item.result?.ok?'✓ ':'! ')+(names[item.name]||item.name)+(item.result?.ok?' — выполнено':' — запрос отклонён');
    d.append(s);
    if(!item.result?.ok){const hint=document.createElement('p');hint.textContent=[item.result?.error?.message,item.result?.error?.hint].filter(Boolean).join(' ');d.append(hint);}
    if(item.name==='search_inforesource'&&item.result?.ok){
      const {resource,query,total_matches,scanned_nodes,requested_depth}=item.result.data;
      const scope=document.createElement('p');
      scope.className='scope';
      scope.textContent=resource.path+' · «'+query+'» · глубина '+requested_depth+
        ' · совпадений '+total_matches+' среди '+scanned_nodes+' узлов';
      d.append(scope);
    }
    p.textContent=JSON.stringify({tool:item.name,arguments:item.arguments,result:item.result},null,2);d.append(p);log.append(d);
  }
  el.append(log);
}

// 6) Verification panel: a fresh read, not a re-reading of the wording.
function verifyButton(el,answerIndex){
  const bar=document.createElement('div');bar.className='answer-actions';
  const button=document.createElement('button');button.type='button';button.className='outline';button.textContent='Проверить данные';
  const status=document.createElement('span');status.className='verify-status';status.setAttribute('role','status');
  bar.append(button,status);el.append(bar);
  button.onclick=async()=>{
    if(busy||!session)return;
    button.disabled=true;status.textContent='Перечитываю тот же экспорт…';
    try{
      const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json','X-Chat-Token':token},
        body:JSON.stringify({session,question:'Проверить данные',action:'verify',answer_index:answerIndex})});
      const data=await r.json();
      if(!r.ok){status.textContent=data.error||'Не удалось проверить данные.';button.disabled=false;return;}
      bar.replaceChildren(verificationPanel(data));
    }catch{status.textContent='Соединение прервано: данные не проверены.';}
    button.disabled=false;
  };
}

function verificationPanel(data){
  const box=document.createElement('section');box.className='grounding '+
    (data.status==='verified'?'cited':data.status==='changed'?'invalid_citations':'uncited');
  const title=document.createElement('strong');
  title.textContent=data.status==='verified'?'ДАННЫЕ ПОДТВЕРЖДЕНЫ ПОВТОРНЫМ ЧТЕНИЕМ':
    data.status==='changed'?'ДАННЫЕ ИЗМЕНИЛИСЬ ПОСЛЕ ОТВЕТА':'ПРОВЕРКА НЕ ВЫПОЛНЕНА';
  const note=document.createElement('p');note.textContent=data.note||'';box.append(title,note);
  if(data.results?.length){
    const list=document.createElement('ul');
    for(const row of data.results){
      const li=document.createElement('li');
      const state={verified:'совпало',changed:'изменилось',error:'ошибка'}[row.status]||row.status;
      li.textContent=(row.tool||'')+(row.path?' · '+row.path:'')+(row.query?' · «'+row.query+'»':'')+
        ' — '+state+(row.before?' ('+row.before+' → '+row.after+')':'')+(row.detail?' · '+row.detail:'');
      list.append(li);
    }
    box.append(list);
  }
  const scope=document.createElement('p');
  scope.textContent='Сравнивается отпечаток того же экспорта. Это не проверка смысла формулировок.';
  box.append(scope);
  return box;
}

// 1) Context meter: how much history the model sees in this dialogue.
function showContext(context){
  if(!context)return;
  const bar=$('#context-bar'),label=$('#context-label'),button=$('#compact');
  bar.hidden=false;button.hidden=!(context.turns>3);
  label.textContent=`Контекст: ${context.turns} ход(ов), ${context.messages} сообщений, ${Math.round(context.characters/1024)} КБ`+
    (context.compacted?' · история сжата':'');
}

$('#compact').addEventListener('click',async()=>{
  if(busy||!session)return;
  const button=$('#compact');button.disabled=true;
  try{
    const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json','X-Chat-Token':token},
      body:JSON.stringify({session,question:'Сжать историю',action:'compact'})});
    const data=await r.json();
    if(!r.ok){$('#hint').textContent=data.error||'Не удалось сжать историю.';button.disabled=false;return;}
    showContext(data.context);
    message('assistant',data.compacted
      ?`История сжата: ${data.dropped_turns} старых ход(ов) заменены краткой сводкой. Теперь модель видит ${data.messages} сообщений.`
      :(data.reason||'История не изменилась.'));
  }catch{$('#hint').textContent='Соединение прервано: история не сжата.';}
  button.disabled=false;
});

async function status(){
  try{
    const r=await fetch('/api/status');if(!r.ok)throw Error();const s=await r.json();token=s.token;
    $('#status').textContent=`${s.model}\n${s.source==='snapshot'?'Сохранённый корень':s.source==='live'?'Живой API':'Режим MCP-сервера'}\n${s.model_configured?'Параметры модели заданы':'Ожидается API-ключ в терминале'}`;
    if(s.mcp_transport)$('#status').textContent+='\nMCP · '+(s.mcp_transport==='external_http'?'внешний HTTP':'встроенный '+s.mcp_transport);
    if(s.generation?.deterministic)$('#status').textContent+='\nВоспроизводимый режим'+(s.provider==='openai'?'':' · seed '+s.generation.seed);
    $('#status').style.whiteSpace='pre-line';
  }catch{$('#status').textContent='Сервер недоступен. Проверьте терминал.';}
}

async function send(question,action=''){
  if(busy||!question.trim())return;
  busy=true;$('#send').disabled=true;$('#reset').disabled=true;
  message('user',question);$('#question').value='';
  const answer=message('assistant',action==='list_materials'?'Читаю каталог MCP…':'Обрабатываю запрос…');
  const waitingTop=history.scrollTop;
  let followReply=true,preservedTop=waitingTop;
  try{
    const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json','X-Chat-Token':token},body:JSON.stringify({session,question,action})});
    const data=await r.json();if(data.session)session=data.session;if(data.reset)session='';
    preservedTop=history.scrollTop;followReply=Math.abs(preservedTop-waitingTop)<8;
    renderChatMarkdown(answer.querySelector('.content'),data.answer||data.error||'Не удалось получить ответ.');
    if(!r.ok)answer.classList.add('error');
    if(data.context)showContext(data.context);
    grounding(answer,data.grounding);
    if(data.grounding)verifyButton(answer,data.answer_index);
    comparison(answer,data.events);ranking(answer,data.events);facts(answer,data.events);events(answer,data.events);
  }catch{
    answer.querySelector('.content').textContent='Соединение прервано. Ответ не подтверждён; начните новый диалог перед повтором.';answer.classList.add('error');
  }finally{
    busy=false;$('#send').disabled=false;$('#reset').disabled=false;
    if(followReply)scrollToMessage(answer);else history.scrollTop=preservedTop;
    updateJump();
  }
}

$('#form').addEventListener('submit',e=>{e.preventDefault();send($('#question').value);});
$('#question').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();send($('#question').value);}});
document.querySelectorAll('[data-question]').forEach(b=>b.addEventListener('click',()=>send(b.dataset.question)));
document.querySelectorAll('[data-catalog]').forEach(button=>button.addEventListener('click',()=>
  send('Какие ресурсы о материалах есть в настроенном каталоге?','list_materials')));
$('#reset').addEventListener('click',async()=>{
  if(busy)return;
  try{
    if(session){const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json','X-Chat-Token':token},body:JSON.stringify({session,question:'reset',reset:true})});if(!r.ok)throw Error();}
    session='';$('#messages').replaceChildren();message('assistant','Новый диалог. Что исследуем?');
    $('#context-bar').hidden=true;$('#context-label').textContent='Контекст: 0 сообщений';$('#compact').hidden=true;
  }catch{$('#hint').textContent='Не удалось завершить диалог. Проверьте соединение.';}
});
status();

function grounding(el,audit){
  if(!audit)return;
  const panel=document.createElement('section');panel.className='grounding '+audit.status;
  const title=document.createElement('strong');
  title.textContent=audit.status==='cited'?'ССЫЛКИ НА ЗАПИСИ ПРОВЕРЕНЫ':'ВЫВОД НЕ ПОДТВЕРЖДЁН ССЫЛКАМИ';
  const note=document.createElement('p');note.textContent=audit.note;panel.append(title,note);
  if(audit.total_sentences>1){
    const coverage=document.createElement('p');
    coverage.textContent=`Ссылками подкреплено ${audit.cited_sentences} из ${audit.total_sentences} утверждений`+
      (audit.coverage<1?' — остальные относятся к пояснениям или оговоркам.':' — все утверждения подкреплены.');
    panel.append(coverage);
    if(audit.unsupported_sentences?.length && audit.coverage<1){
      const details=document.createElement('details'),summary=document.createElement('summary');
      summary.textContent='Утверждения без прямой ссылки';
      const list=document.createElement('ul');
      for(const sentence of audit.unsupported_sentences){
        const li=document.createElement('li');li.textContent=sentence;list.append(li);
      }
      details.append(summary,list);panel.append(details);
    }
  }
  for(const [label,refs] of [
    ['Требуют повторного чтения',audit.historical_citations],
    ['Не найдены в полученных данных',audit.unknown_citations]
  ]){
    if(refs?.length){const warning=document.createElement('p');warning.textContent=label+': '+refs.map(ref=>'['+ref+']').join(', ');panel.append(warning);}
  }
  const targets=new Map();
  for(const source of audit.sources||[]){
    const d=document.createElement('details'),summary=document.createElement('summary');
    summary.textContent='['+source.evidence_id+'] '+source.trail.join(' → ');
    const provenance=document.createElement('p');
    const sourceLabel={live_api:'Живой API IACPaaS',saved_snapshot:'Сохранённый снимок IACPaaS'}[source.source]||source.source;
    provenance.textContent=source.resource.title+' · '+source.resource.path+' · '+
      (source.resource.resource_id?'id '+source.resource.resource_id+' · ':'')+
      sourceLabel+' · Глубина '+source.requested_depth;
    if(source.export_sha256)provenance.textContent+=' · Экспорт '+source.export_sha256.slice(0,12)+'…';
    if(source.revalidated)provenance.textContent+=' · Источник из истории подтверждён повторным чтением того же экспорта';
    const locator=document.createElement('p');locator.textContent='Указатель в данных: '+(source.pointer||'(корень)');
    const raw=document.createElement('pre');raw.textContent=JSON.stringify({fields:source.fields,children:source.children,children_truncated:source.children_truncated},null,2);
    d.append(summary,provenance,locator);
    d.append(raw);panel.append(d);targets.set(source.evidence_id,d);
  }
  el.append(panel);
  // Turn existing evidence markers into local controls, never into model-supplied URLs.
  const walker=document.createTreeWalker(el.querySelector('.content'),NodeFilter.SHOW_TEXT);
  const nodes=[];while(walker.nextNode())nodes.push(walker.currentNode);
  for(const text of nodes){
    if(text.parentElement.closest('pre,code,a,button'))continue;
    const pattern=/\[(E[A-Za-z0-9]+(?:\s*[,;]\s*E[A-Za-z0-9]+)*)\]/g;
    let found,offset=0;const fragment=document.createDocumentFragment();
    while((found=pattern.exec(text.nodeValue))){
      fragment.append(document.createTextNode(text.nodeValue.slice(offset,found.index)));
      for(const ref of found[1].split(/\s*[,;]\s*/)){
        const target=targets.get(ref);
        if(target){
          const button=document.createElement('button');button.type='button';button.className='evidence-link';
          button.textContent='['+ref+']';button.title='Показать исходную запись';
          button.onclick=()=>{target.open=true;target.scrollIntoView({block:'nearest',behavior:'smooth'});};
          fragment.append(button);
        }else fragment.append(document.createTextNode('['+ref+']'));
      }
      offset=pattern.lastIndex;
    }
    if(offset){fragment.append(document.createTextNode(text.nodeValue.slice(offset)));text.replaceWith(fragment);}
  }
}

function comparison(el,items){
  const found=(items||[]).filter(e=>e.event==='tool_call'&&e.name==='compare_node_children'&&e.result?.ok).at(-1);
  if(!found)return;
  const data=found.result.data,panel=document.createElement('section');panel.className='comparison';
  const title=document.createElement('strong');title.textContent='ПЕРЕСЕЧЕНИЕ СПИСКОВ — РЕЗУЛЬТАТ КОДА';
  const paths=document.createElement('p');paths.textContent=data.left.trail.join(' → ')+' / '+data.right.trail.join(' → ');
  const list=document.createElement('ul');
  for(const item of data.common){
    const li=document.createElement('li');li.textContent=item.label+' — слева: '+
      item.left_evidence.map(e=>e.evidence_id).join(', ')+', справа: '+item.right_evidence.map(e=>e.evidence_id).join(', ');
    list.append(li);
  }
  const scope=document.createElement('p');scope.textContent=data.rule+' Результат относится только к выбранным спискам.';
  if(!data.common.length){const empty=document.createElement('p');empty.textContent='В этих двух списках совпадающих меток не найдено.';list.append(empty);}
  panel.append(title,paths,list,scope);el.append(panel);
}

function ranking(el,items){
  const found=(items||[]).filter(e=>e.event==='tool_call'&&e.name==='rank_records_by_percentage'&&e.result?.ok).at(-1);
  if(!found)return;
  const data=found.result.data,panel=document.createElement('section');panel.className='comparison';
  const title=document.createElement('strong');title.textContent='РЕЙТИНГ ИЗ IACPAAS';
  const scope=document.createElement('p');
  const bases={volume:'объёмная',mass:'массовая',mole:'молярная'};
  scope.textContent=data.group.trail.join(' → ')+' · '+bases[data.percent_basis]+' доля · записей с числом '+data.matched_records+' · пропущено '+data.skipped_records+' · глубина '+data.requested_depth;
  const list=document.createElement('ol');
  for(const row of data.ranking){
    const li=document.createElement('li');
    li.textContent=row.record.trail.at(-1)+' — '+row.percent.replace('.',',')+' %';
    const details=document.createElement('details'),summary=document.createElement('summary'),source=document.createElement('pre');
    summary.textContent='Состав и исходная доля';
    source.textContent=JSON.stringify({состав:row.composition,доля:row.percentage},null,2);
    details.append(summary,source);li.append(details);
    list.append(li);
  }
  panel.append(title,scope,list);el.append(panel);
}
