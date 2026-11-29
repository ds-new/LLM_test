# 拉取 bundle（给执行拉取的智能体）
浏览器 REPL（标签页 URL 含 3c7k-d131a3e7），代码包在 { } 里：
```js
{
  const tabs = await browser.tabs.list();
  const t = tabs.find(x => x.url.includes('3c7k-d131a3e7'));
  const tab = await browser.tabs.get(t.id);
  const get = (rel) => tab.page.evaluate(async (rel) => {
    const r = await fetch('/jupyter/api/contents/' + rel + '?content=1&type=file&format=text');
    return r.status === 200 ? (await r.json()).content : 'HTTP ' + r.status; }, rel);
  console.log(await get('autodl-tmp/arl/analysis/out/bundle/INDEX.txt'));   // 然后逐块 c0.b64, c1.b64, ...
}
```
每块原样写到 `work/analysis/incoming/c<i>.b64`（heredoc 后 `tr -d '\n'`），INDEX.txt 同样；`bash run_all.sh` 会逐块校验 md5，只需重抄报错的块。
