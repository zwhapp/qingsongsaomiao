// 探针5：验证 rdb 客户端的 select / rpc 调用方式与返回结构。
const cloudbase = require('@cloudbase/node-sdk');

function protoMethods(o) {
  try {
    const p = Object.getPrototypeOf(o) || {};
    return Object.getOwnPropertyNames(p).filter((n) => n !== 'constructor' && typeof o[n] === 'function');
  } catch (e) {
    return ['ERR:' + e.message];
  }
}

exports.main = async () => {
  const out = {};
  const app = cloudbase.init({ env: process.env.TCB_ENV });

  try {
    const rdb = app.rdb();
    out.rdbKeys = Object.keys(rdb);

    const q = rdb.from('counter');
    out.queryMethods = protoMethods(q);

    // 1) 读取
    try {
      const sel = await q.select('*');
      out.select = JSON.stringify(sel).slice(0, 400);
    } catch (e) {
      out.selectErr = String(e && e.message || e).slice(0, 300);
    }

    // 2) 原子自增（调用数据库函数）
    try {
      const rpc = await rdb.rpc('increment_counter', { k: 'downloads' });
      out.rpc = JSON.stringify(rpc).slice(0, 400);
    } catch (e) {
      out.rpcErr = String(e && e.message || e).slice(0, 300);
    }

    // 3) 自增后再读一次
    try {
      const sel2 = await rdb.from('counter').select('*');
      out.select2 = JSON.stringify(sel2).slice(0, 400);
    } catch (e) {
      out.select2Err = String(e && e.message || e).slice(0, 300);
    }
  } catch (e) {
    out.error = String(e && e.message || e).slice(0, 300);
  }

  return {
    statusCode: 200,
    headers: { 'content-type': 'application/json; charset=utf-8' },
    body: JSON.stringify(out, null, 2),
  };
};
