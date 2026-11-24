// 轻松扫描 APK 下载计数器 · 腾讯云开发(TCB) 云函数
//
// URL 契约（与 Cloudflare 版一致，页面端无需改动）：
//   GET /dl     -> 计数 +1，然后 302 跳转到 APK 真实分享页
//   GET /count  -> {"count": N}
//   GET /health -> "ok"
//
// 存储：TCB 关系型数据库(PostgreSQL)，通过 app.rdb() 的 PostgREST 接口访问。
// 原子性：/dl 调用数据库函数 increment_counter()（SECURITY DEFINER），
//         在库内执行 INSERT ... ON CONFLICT DO UPDATE SET count = count + 1，
//         并发下载不会丢计数。
//
// 环境变量：TCB_ENV（云开发环境 ID）
// 凭证：node-sdk 自动读取云函数运行时注入的 TENCENTCLOUD_SECRETID/SECRETKEY，无需写入根密钥。

const cloudbase = require('@cloudbase/node-sdk');

const SHARE_URL =
  'https://r4.sgwbox.com/fileshare/?tcid=n3686A123003D8&code=efkrcBI7E_2JXYwcujCpnQACxnACM9JD3lpiz_8xcdSpABcL&cmd=list';

const TABLE = 'counter';
const DOC = 'downloads';

const app = cloudbase.init({ env: process.env.TCB_ENV });

async function getCount() {
  const rdb = app.rdb();
  const r = await rdb.from(TABLE).select('*');
  const rows = (r && r.data) || [];
  const row = rows.find((x) => x.id === DOC);
  return row ? Number(row.count) || 0 : 0;
}

async function incr() {
  const rdb = app.rdb();
  const r = await rdb.rpc('increment_counter', { k: DOC });
  if (r && !r.error && typeof r.data === 'number') return r.data;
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
  // 兼容两种调用形态：路径 (/dl) 与 query (?op=dl)
  const path = (event && (event.path || (event.http && event.http.path))) || '';
  const qs = (event && (event.queryStringParameters || event.queryString)) || {};
  const op = String(path.replace(/^\/+|\/+$/g, '') || qs.op || '').toLowerCase();

  try {
    if (op === 'dl') {
      await incr();
      return {
        statusCode: 302,
        headers: { Location: SHARE_URL, 'cache-control': 'no-store' },
        body: '',
      };
    }
    if (op === 'count') {
      return json({ count: await getCount() });
    }
    if (op === 'health') {
      return {
        statusCode: 200,
        headers: { 'access-control-allow-origin': '*' },
        body: 'ok',
      };
    }
  } catch (e) {
    return json({ error: (e && e.message) || String(e) }, 500);
  }

  return {
    statusCode: 404,
    headers: { 'access-control-allow-origin': '*' },
    body: 'not found: ' + (op || '(empty)'),
  };
};
