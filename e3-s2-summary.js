'use strict';
window.addEventListener('message',event=>{
 if(event.origin!=='https://weight-editing-e3-s2-results.cheongyue-cn.chatgpt.site'||event.data?.type!=='e3-s2-summary')return;
 const d=event.data,n=d.count;if(!Number.isInteger(n)||n<0||n>100||n%10)return;
 const intro=document.getElementById('e3-s2-result-intro'),tables=document.getElementById('e3-s2-result-tables');if(!intro||!tables)return;
 intro.textContent=n?`禁止拟合权重的新批次：已发布 ${n} 张图像，${d.valid} 个得到 SIREN，${d.failed} 个未得到模型。`:'按禁止拟合任何网络权重的约束重跑 100 张；旧批次已撤下，每完成 10 张更新一批。';
 const values=[d.mean_metrics,d.mean_reference_metrics],counts=[d.valid,n];
 tables.querySelectorAll('.result-stat').forEach((s,i)=>{s.querySelector('thead th:last-child').textContent=`均值（${counts[i]}张）`;s.querySelectorAll('tbody tr').forEach((tr,j)=>{const key=['psnr','ssim','mse'][j],v=values[i]?.[key];tr.lastElementChild.textContent=v==null?'—':key==='psnr'?Number(v).toFixed(2)+' dB':key==='ssim'?Number(v).toFixed(6):Number(v).toExponential(2);});});
});
