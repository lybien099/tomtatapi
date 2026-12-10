const $ = id => document.getElementById(id);
let data = null, prompts = null, dataName = '', promptName = '', jobId = null, polling = false, busy = false, configs = {};
let entityData = null, pendingEntityFile = null;
const statusNames = {running:'Đang chạy',cancelling:'Đang dừng',completed:'Hoàn thành',completed_with_errors:'Có lỗi',cancelled:'Đã dừng',failed:'Thất bại'};
function notice(text, error=false){$('notice').textContent=text;$('notice').className='notice'+(error?' error':'');$('notice').hidden=!text;}
async function api(path,body){const response=await fetch(path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const result=await response.json();if(!response.ok)throw new Error(result.error||'Không thể kết nối ứng dụng.');return result;}
function inputs(){if(pendingEntityFile)throw new Error('Đang đọc tệp thực thể.');if(!data||!prompts)throw new Error('Hãy tải cả data và prompt (JSON hoặc CSV).');return {data,prompts,entity_data:entityData,document_field:$('field').value.trim(),data_filename:dataName,prompt_filename:promptName};}
function invalidate(){['doc-count','prompt-count','request-count'].forEach(id=>$(id).textContent='—');$('preview-content').textContent='Bấm Kiểm tra dữ liệu để xem trước.';}
function updateProvider(){
 const c=configs[$('provider').value];
 const selected=$('model').value;
 $('model').replaceChildren();
 if(c&&c.ready){
  for(const name of c.models){const option=document.createElement('option');option.value=name;option.textContent=name;$('model').append(option);}
  if(c.models.includes(selected))$('model').value=selected;
  $('provider-status').textContent=`Đã cấu hình API key · ${c.models.length} model để chọn.`;
 }else{
  const option=document.createElement('option');option.value='';option.textContent=c&&c.models.length?'Điền API key trong .env để chọn model':'Chưa có model trong .env';$('model').append(option);
  $('provider-status').textContent=!c?'Chưa tải được cấu hình .env.':!c.key_configured?`Chưa có ${$('provider').value.toUpperCase()}_API_KEY trong .env.`:'Đã có API key nhưng chưa có danh sách model trong .env.';
 }
 $('model').disabled=busy||!c?.ready;
 $('run').disabled=busy||!c?.ready;
}
async function refreshConfig(){configs=(await api('/api/config')).providers;updateProvider();}
function setBusy(value){busy=value;['provider','data-file','prompt-file','entity-file','choose-entities','clear-entities','field','sample','validate','refresh-config'].forEach(id=>$(id).disabled=value);$('cancel').disabled=!value;updateProvider();}
function updatePreview(result) {
 $('doc-count').textContent = result.documents;
 $('prompt-count').textContent = result.prompts;
 $('request-count').textContent = result.requests;
 const records = result.preview.map(row => {
  const guid = row.guid ? ` · GUID ${row.guid}` : '';
  const contents = [`VĂN BẢN ${row.row}${guid} · ${row.title}\n${row.text}`];
  for (const prompt of row.rendered_prompts) {
   const total = prompt.reference_entities.length;
   const target = prompt.minimum_entities === undefined ? '' : ` · cần giữ ${prompt.minimum_entities}/${total}`;
   contents.push(`${prompt.name} ĐÃ ĐIỀN · ${total} thực thể${target}\n${prompt.user_prompt}`);
  }
  return contents.join('\n\n');
 });
 const templates = result.prompt_preview.map(prompt => `${prompt.name}: ${prompt.text}`);
 $('preview-content').textContent = [...records, `MẪU PROMPT\n${templates.join('\n\n')}`].join('\n\n');
}
async function validate(){const result=await api('/api/validate',inputs());updatePreview(result);return result;}
async function upload(id,kind){const file=$(id).files[0];if(!file)return;try{if(file.size>24*1024*1024)throw new Error('File quá lớn. Chọn file nhỏ hơn 24 MB.');if(!/\.(json|csv)$/i.test(file.name))throw new Error('Chỉ hỗ trợ file JSON hoặc CSV.');const content=(await file.text()).replace(/^\uFEFF/,'');const parsed=file.name.toLowerCase().endsWith('.csv')?(await api('/api/import',{content,filename:file.name,kind:kind==='data'?'data':'prompts'})).parsed:JSON.parse(content);if(kind==='data'){data=parsed;dataName=file.name;$('data-label').textContent=file.name;}else{prompts=parsed;promptName=file.name;$('prompt-label').textContent=file.name;}invalidate();notice('Đã tải file. Bấm Kiểm tra dữ liệu để xem trước.');}catch(e){$(id).value='';if(kind==='data'){data=null;dataName='';$('data-label').textContent='Chọn file văn bản';}else{prompts=null;promptName='';$('prompt-label').textContent='Chọn file prompt';}invalidate();notice(e instanceof SyntaxError?'File không phải JSON hợp lệ.':e.message,true);}}
$('data-file').addEventListener('change',()=>upload('data-file','data'));
$('prompt-file').addEventListener('change',()=>upload('prompt-file','prompts'));
function clearEntityUpload() {
 entityData = null;
 pendingEntityFile = null;
 $('entity-file').value = '';
 $('entity-label').textContent = '';
 $('entity-label').hidden = true;
 $('clear-entities').hidden = true;
 invalidate();
}
$('choose-entities').addEventListener('click', () => $('entity-file').click());
$('clear-entities').addEventListener('click', () => {
 clearEntityUpload();
 notice('Đã bỏ tệp thực thể riêng.');
});
$('entity-file').addEventListener('change', async () => {
 const file = $('entity-file').files[0];
 if (!file) return;
 pendingEntityFile = file;
 try {
  if (file.size > 24 * 1024 * 1024) throw new Error('Tệp thực thể phải nhỏ hơn 24 MB.');
  if (!/\.(json|csv)$/i.test(file.name)) throw new Error('Tệp thực thể phải là JSON hoặc CSV.');
  const content = (await file.text()).replace(/^\uFEFF/, '');
  const parsed = /\.csv$/i.test(file.name)
   ? (await api('/api/import', {content, filename: file.name, kind: 'data'})).parsed
   : JSON.parse(content);
  if (pendingEntityFile !== file) return;
  entityData = parsed;
  if (entityData === null) throw new Error('Tệp thực thể không có bản ghi.');
  $('entity-label').textContent = file.name;
  $('entity-label').hidden = false;
  $('clear-entities').hidden = false;
  invalidate();
  notice('Đã tải tệp thực thể. Bấm Kiểm tra dữ liệu để ghép theo GUID và xem trước.');
 } catch (error) {
  if (pendingEntityFile !== file) return;
  clearEntityUpload();
  notice(error instanceof SyntaxError ? 'Tệp thực thể không phải JSON hợp lệ.' : error.message, true);
 } finally {
  if (pendingEntityFile === file) pendingEntityFile = null;
 }
});
$('field').addEventListener('input',invalidate);
$('provider').addEventListener('change',()=>{$('model').value='';updateProvider();});
$('refresh-config').addEventListener('click',async()=>{try{await refreshConfig();notice('Đã đọc lại cấu hình .env.');}catch(e){configs={};updateProvider();notice(e.message,true);}});
$('validate').addEventListener('click',async()=>{try{const r=await validate();$('preview').open=true;notice(`Dữ liệu hợp lệ: ${r.documents} văn bản × ${r.prompts} prompt = ${r.requests} lượt gọi. Chưa gọi API.`);}catch(e){notice(e.message,true);}});
$('sample').addEventListener('click',async()=>{try{const sample=await api('/api/samples');data=sample.data;prompts=sample.prompts;dataName='data_sample.json';promptName='prompts_d50_d100.json';$('data-label').textContent=dataName;$('prompt-label').textContent=promptName;$('data-file').value='';$('prompt-file').value='';$('field').value='document';clearEntityUpload();await validate();$('preview').open=true;notice('Đã nạp mẫu D50/D100 và dựng thử prompt. Chưa gọi API.');}catch(e){notice(e.message,true);}});
let rendered = 0;
function updateJob(state){$('state').textContent=statusNames[state.status]||state.status;$('progress').max=state.total||1;$('progress').value=state.done;$('progress-percent').textContent=Math.round(state.done/(state.total||1)*100)+'%';$('progress-text').textContent=`${state.done}/${state.total} · ${state.message}`;$('success-count').textContent=`${state.success} thành công`;$('error-count').textContent=`${state.errors} lỗi / chưa đầy đủ`;
 for(const item of state.results.slice(rendered)){if(rendered===0)$('results').replaceChildren();const card=document.createElement('article');card.className='result';const head=document.createElement('div');head.className='result-header';const title=document.createElement('strong');title.textContent=`Văn bản ${item.row}${item.title?' · '+item.title:''}`;const prompt=document.createElement('span');prompt.textContent=item.prompt_name;const badge=document.createElement('span');badge.className='result-status'+(item.status!=='success'?' error':'');badge.textContent=item.status==='success'?'Thành công':item.status==='incomplete'?'Chưa đầy đủ':'Lỗi';head.append(title,prompt,badge);const text=document.createElement('p');text.textContent=item.summary||(typeof item.error==='object'?`${item.error.message}${item.error.http_status?' (HTTP '+item.error.http_status+')':''}`:item.error)||'Không có nội dung.';card.append(head,text);$('results').append(card);rendered++;}
 if(state.download_ready){$('download').href=`/api/jobs/${jobId}/download`;$('download').hidden=false;}
}
async function poll(){if(polling)return;polling=true;try{const state=await api(`/api/jobs/${jobId}`);updateJob(state);const active=['running','cancelling'].includes(state.status);if(active)setTimeout(poll,1000);else{setBusy(false);$('cancel').disabled=true;notice(state.message,state.status==='failed'||state.status==='completed_with_errors');}}catch(e){notice('Mất kết nối. Ứng dụng sẽ thử lại; các kết quả đã lưu vẫn ở outputs_api.',true);setTimeout(poll,3000);}finally{polling=false;}}
$('run').addEventListener('click',async()=>{if(busy)return;setBusy(true);try{await validate();const model=$('model').value.trim();if(!model)throw new Error('Chọn model đã cấu hình trong .env trước khi chạy.');const result=await api('/api/jobs',{...inputs(),provider:$('provider').value,model});jobId=result.id;rendered=0;$('results').replaceChildren();$('download').hidden=true;sessionStorage.setItem('summary-job',jobId);notice('Đang tóm tắt. Bạn có thể dừng sau request hiện tại.');poll();}catch(e){setBusy(false);notice(e.message,true);}});
$('cancel').addEventListener('click',async()=>{try{$('cancel').disabled=true;await api(`/api/jobs/${jobId}/cancel`,{});notice('Đã yêu cầu dừng. Chờ request hiện tại kết thúc; kết quả đã có được giữ lại.');}catch(e){notice(e.message,true);$('cancel').disabled=false;}});
async function init(){try{await refreshConfig();const saved=sessionStorage.getItem('summary-job');if(saved){try{const state=await api(`/api/jobs/${saved}`);jobId=saved;rendered=0;updateJob(state);if(['running','cancelling'].includes(state.status)){setBusy(true);poll();}}catch{sessionStorage.removeItem('summary-job');}}}catch(e){notice('Chưa kết nối được ứng dụng. Giữ cửa sổ chạy server đang mở rồi tải lại trang.',true);}}
init();
