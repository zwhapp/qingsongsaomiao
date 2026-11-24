// 腾讯云开发(TCB) 云函数入口：复用与 Cloudflare 版相同的 URL 契约
//   GET /dl     -> 计数 +1 然后 302 跳转到 APK 真实分享页
//   GET /count  -> {"count": N}
//   GET /health -> ok
// 持久化：TCB 数据库集合 `counter` 文档 `downloads`，字段 `count` 用 _.inc 原子自增。
//
// 部署所需环境变量（由部署脚本 / 控制台注入）：
//   TCB_ENV   云开发环境 ID
//
// 说明：在 TCB 云函数运行时内，@cloudbase/node-sdk 会用环境自身身份自动初始化，
//       无需把腾讯云根密钥写进函数，安全性更好。

const cloudbase = require('@cloudbase/node-sdk');

const SHARE_URL =
  'https://r4.sgwbox.com/fileshare/?tcid=n3686A123003D8&code=efkrcBI7E_2JXYwcujCpnQACxnACM9JD3lpiz_8xcdSpABcL&cmd=list';

const app = cloudbase.init({ env: process.env.TCB_ENV });
const db = app.database();
const _ = db.command;

const COL = 'counter';
const DOC = 'downloads';

async function getCount() {
  const r = await db.collection(COL).doc(DOC).get();
  if (r.data && r.data.length) return Number(r.data[0].count) || 0;
  return 0;
}

async function incr() {
  const r = await db.collection(COL).doc(DOC).get();
  if (!r.data || r.data.length === 0) {
    // 首次：先建文档（并发时可能报错“已存在”，忽略即可，下一行 inc 会补上）
    try {
      await db.collection(COL).add({ _id: DOC, count: 1 });
      return 1;
    } catch (e) {
      await db.collection(COL).doc(DOC).update({ count: _.inc(1) });
      return getCount();
    }
  }
  await db.collection(COL).doc(DOC).update({ count: _.inc(1) });
  return getCount();
}

function json(body, status) {
  return {
    statusCode: status || 200,
    headers: {
      'content-type': 'application/json; charset=utf-8',
      'cache-control': 'no-store',
      'access-control-allow-origin': '*',
    },
    body: JSON.stringify(body),
  };
}

exports.main = async (event) => {
  // TCB 云接入(HTTP) 把路径放在 event.path（旧版 event.http.path）
  const path = (event && (event.path || (event.http && event.http.path))) || '/';

  if (path === '/dl') {
    await incr();
    return {
      statusCode: 302,
      headers: { Location: SHARE_URL, 'cache-control': 'no-store' },
      body: '',
    };
  }
  if (path === '/count') {
    return json({ count: await getCount() });
  }
  if (path === '/health') {
    return {
      statusCode: 200,
      headers: { 'access-control-allow-origin': '*' },
      body: 'ok',
    };
  }
  return {
    statusCode: 404,
    headers: { 'access-control-allow-origin': '*' },
    body: 'not found',
  };
};
