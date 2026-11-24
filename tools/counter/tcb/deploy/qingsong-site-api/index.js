// 轻松扫描落地页 · 站点数据 API（腾讯云开发 TCB 云函数）
//
// URL 契约（页面端只依赖这一个后端）：
//   GET  /health            -> "ok"
//   GET  /view              -> 页面浏览量 +1，返回 {"views":N}
//   GET  /stats             -> {"views":N,"downloads":M}（不自增）
//   GET  /version           -> GitHub Releases 版本信息（服务端缓存 10 分钟，含更新日志/资产/累计下载）
//   GET  /msg?page&size     -> 留言分页列表 {"items":[...],"total","page","size","pages"}
//   POST /msg               -> 提交留言 {nick,rating,text}（频率限制 + 敏感词 + 链接过滤）
//   POST /msg/delete        -> 软删除留言 {id,token}（ADMIN_TOKEN 保护）
//   GET  /dl?u=<url>        -> 下载计数 +1 后 302 到目标（白名单主机）；无 u 时跳最新 Release 资产
//
// 存储：TCB 关系型数据库(PostgreSQL)，经 app.rdb()(PostgREST) 的 rpc 调用
//       SECURITY DEFINER 函数（list_messages / insert_message / count_recent_msgs /
//       hide_message / increment_counter）。
// 环境变量：TCB_ENV、ADMIN_TOKEN（留言管理口令，为空则关闭删除接口）。
// 凭证：node-sdk 自动读取运行时注入的 TENCENTCLOUD_SECRETID/SECRETKEY，不写根密钥。

const cloudbase = require('@cloudbase/node-sdk');
const crypto = require('crypto');

const TCB_ENV = process.env.TCB_ENV;
const ADMIN_TOKEN = process.env.ADMIN_TOKEN || '';
const GH_REPO = 'zwhapp/qingsongsaomiao';
const GH_API = 'https://api.github.com/repos/' + GH_REPO + '/releases?per_page=100';
const GH_UA = 'qingsong-site-api';
const GH_TTL_MS = 10 * 60 * 1000;
const IP_SALT = 'qingsong-site-2026';

// /dl 白名单主机：GitHub 官方与国内镜像
// 2026-10-24 实测（上海电信，71.5MB APK）：gh-proxy.org 0.14-0.23MB/s（最快）、
// ghfast.top 0.17-0.35MB/s、gh-proxy.com 0.09-0.14MB/s 可用；
// ghproxy.net 仅 0.01MB/s、github.moeyy.xyz / kkgithub.com(DNS污染) 已不可达，
// 故从页面镜像卡移除，白名单保留兼容旧分享链接。
const DL_HOSTS = [
  'github.com',
  'www.github.com',
  'objects.githubusercontent.com',
  'raw.githubusercontent.com',
  'gh-proxy.org',
  'www.gh-proxy.org',
  'gh-proxy.com',
  'www.gh-proxy.com',
  'ghfast.top',
  'www.ghfast.top',
  'ghproxy.net',
  'www.ghproxy.net',
  'mirror.ghproxy.com',
  'github.moeyy.xyz',
  'kkgithub.com',
  'www.kkgithub.com',
  // Gitee 国内高速源（实测 ~2MB/s，比 gh-proxy 快一个数量级）
  'gitee.com',
  'www.gitee.com',
];

// 敏感词（命中即拒，不回显具体词项）
const SENSITIVE = [
  '法轮功', '六四', '天安门事件', '台独', '港独', '疆独', '藏独', '达赖', '热比娅',
  '民运', '反共', '颠覆国家', '煽动颠覆', '分裂国家',
  '恐怖主义', '爆炸物', '制毒', '冰毒', '海洛因',
  '色情', '裸聊', '约炮', '卖淫', '嫖娼',
  '赌博', '博彩', '六合彩', '赌场',
  '代购', '加微信', '微信号', '办证', '刻章', '开发票', '洗钱', '高利贷',
  '刷单', '兼职日结', '网赚', '灰产', '接单',
  '傻逼', '煞笔', '傻逼', '去死', '操你', '草你', '他妈', '尼玛',
];

const app = cloudbase.init({ env: TCB_ENV });
const rdb = () => app.rdb();

// ---------------------------------------------------------------- 基础工具

function corsHeaders() {
  return {
    'access-control-allow-origin': '*',
    'access-control-allow-methods': 'GET,POST,OPTIONS',
    'access-control-allow-headers': 'content-type',
    'access-control-max-age': '600',
  };
}

function json(body, status) {
  return {
    statusCode: status || 200,
    headers: Object.assign({ 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' }, corsHeaders()),
    body: JSON.stringify(body),
  };
}

function text(body, status) {
  return {
    statusCode: status || 200,
    headers: Object.assign({ 'content-type': 'text/plain; charset=utf-8', 'cache-control': 'no-store' }, corsHeaders()),
    body: String(body),
  };
}

function redirect(location) {
  return { statusCode: 302, headers: Object.assign({ Location: location, 'cache-control': 'no-store' }, corsHeaders()), body: '' };
}

function clientIp(event) {
  const h = (event && event.headers) || (event && event.http && event.http.headers) || {};
  const lower = {};
  for (const k of Object.keys(h)) lower[k.toLowerCase()] = h[k];
  const cand =
    (lower['x-forwarded-for'] || '').split(',')[0].trim() ||
    lower['x-real-ip'] ||
    lower['x-client-ip'] ||
    lower['client-ip'] ||
    (event && event.requestContext && event.requestContext.sourceIp) ||
    (event && event.http && event.http.sourceIp) ||
    '';
  return String(cand || '').slice(0, 64);
}

function ipHash(ip) {
  if (!ip) return 'anon';
  return crypto.createHash('sha256').update(ip + '|' + IP_SALT).digest('hex').slice(0, 16);
}

function cleanStr(s, max) {
  return String(s == null ? '' : s)
    .replace(/[<>]/g, '')
    // eslint-disable-next-line no-control-regex
    .replace(/[\u0000-\u001f\u007f]/g, ' ')
    .trim()
    .slice(0, max);
}

function findSensitive(s) {
  const low = String(s).toLowerCase();
  for (const w of SENSITIVE) {
    if (low.indexOf(w.toLowerCase()) !== -1) return w;
  }
  return null;
}

// ---------------------------------------------------------------- 计数

async function incrCounter(k) {
  const r = await rdb().rpc('increment_counter', { k: k });
  if (r && !r.error && typeof r.data === 'number') return r.data;
  throw new Error('increment_counter failed');
}

async function getCounter(k) {
  const r = await rdb().from('counter').select('*');
  const rows = (r && r.data) || [];
  const row = rows.find((x) => x.id === k);
  return row ? Number(row.count) || 0 : 0;
}

// ---------------------------------------------------------------- GitHub Releases 缓存

function slimReleases(data) {
  const list = Array.isArray(data) ? data : [];
  let totalDownloads = 0;
  const releases = list.map((rel) => {
    const assets = (rel.assets || []).map((a) => {
      totalDownloads += a.download_count || 0;
      return {
        name: a.name,
        size: a.size || 0,
        downloadCount: a.download_count || 0,
        url: a.browser_download_url,
      };
    });
    return {
      tag: rel.tag_name,
      name: rel.name || rel.tag_name,
      publishedAt: rel.published_at || rel.created_at || '',
      body: rel.body || '',
      assets: assets,
    };
  });
  return { releases: releases, totalDownloads: totalDownloads, releaseCount: releases.length };
}

async function fetchGithub() {
  const resp = await fetch(GH_API, { headers: { Accept: 'application/vnd.github+json', 'User-Agent': GH_UA } });
  if (!resp.ok) throw new Error('github http ' + resp.status);
  return resp.json();
}

async function getVersionPayload() {
  // 读缓存
  let cached = null;
  try {
    const r = await rdb().from('gh_cache').select('*');
    const rows = (r && r.data) || [];
    const row = rows.find((x) => x.k === 'releases');
    if (row && row.payload) cached = { payload: row.payload, fetchedAt: row.fetched_at };
  } catch (e) {
    cached = null;
  }
  const age = cached && cached.fetchedAt ? Date.now() - new Date(cached.fetchedAt).getTime() : Infinity;
  if (cached && age < GH_TTL_MS) {
    return { payload: cached.payload, fetchedAt: cached.fetchedAt, stale: false };
  }
  // 过期或缺失 → 拉取 GitHub
  try {
    const data = await fetchGithub();
    const slim = slimReleases(data);
    const nowIso = new Date().toISOString();
    try {
      await rdb().rpc('upsert_gh_cache', { k: 'releases', payload: slim });
    } catch (e) {
      /* 缓存写入失败不致命：本次仍返回实时数据 */
    }
    return { payload: slim, fetchedAt: nowIso, stale: false };
  } catch (e) {
    if (cached) return { payload: cached.payload, fetchedAt: cached.fetchedAt, stale: true };
    throw e;
  }
}

// ---------------------------------------------------------------- 路由

exports.main = async (event) => {
  const path = String((event && (event.path || (event.http && event.http.path))) || '').replace(/^\/+|\/+$/g, '').toLowerCase();
  const qs = (event && (event.queryStringParameters || event.queryString)) || {};
  const method = String((event && (event.httpMethod || (event.http && event.http.method))) || 'GET').toUpperCase();
  const op = path || String(qs.op || '').toLowerCase();

  if (method === 'OPTIONS') {
    return { statusCode: 204, headers: corsHeaders(), body: '' };
  }

  try {
    if (op === 'health') return text('ok');

    if (op === 'view') {
      const views = await incrCounter('pageviews');
      return json({ views: views });
    }

    if (op === 'stats') {
      const [views, downloads] = await Promise.all([getCounter('pageviews'), getCounter('downloads')]);
      return json({ views: views, downloads: downloads });
    }

    if (op === 'version') {
      const v = await getVersionPayload();
      const p = v.payload || { releases: [], totalDownloads: 0, releaseCount: 0 };
      const latest = p.releases && p.releases.length ? p.releases[0] : null;
      return json({
        ok: true,
        stale: !!v.stale,
        fetchedAt: v.fetchedAt,
        latest: latest,
        releases: p.releases || [],
        totalDownloads: p.totalDownloads || 0,
        releaseCount: p.releaseCount || 0,
      });
    }

    if (op === 'msg' && method === 'GET') {
      const page = Math.max(1, parseInt(qs.page, 10) || 1);
      const size = Math.min(50, Math.max(1, parseInt(qs.size, 10) || 10));
      const r = await rdb().rpc('list_messages', { p_page: page, p_size: size });
      if (r && !r.error && r.data) return json(r.data);
      return json({ items: [], total: 0, page: page, size: size, pages: 1 });
    }

    if (op === 'msg' && method === 'POST') {
      let body = {};
      try {
        const raw = event && event.body ? String(event.body) : '{}';
        const s = event && event.isBase64Encoded ? Buffer.from(raw, 'base64').toString('utf8') : raw;
        body = JSON.parse(s || '{}');
      } catch (e) {
        return json({ ok: false, error: '请求格式不正确' }, 400);
      }
      const nick = cleanStr(body.nick, 20);
      const content = cleanStr(body.text, 300);
      const rating = Math.max(1, Math.min(5, parseInt(body.rating, 10) || 5));
      if (!nick) return json({ ok: false, error: '请填写昵称' }, 400);
      if (!content) return json({ ok: false, error: '请填写留言内容' }, 400);
      if (/https?:\/\/|www\./i.test(content)) {
        return json({ ok: false, error: '留言中暂不支持放置链接' }, 400);
      }
      const hit = findSensitive(nick) || findSensitive(content);
      if (hit) return json({ ok: false, error: '内容未通过审核，请修改后再试' }, 400);

      const ip = ipHash(clientIp(event));
      const [recent30, recentHour] = await Promise.all([
        rdb().rpc('count_recent_msgs', { p_ip_hash: ip, p_seconds: 30 }),
        rdb().rpc('count_recent_msgs', { p_ip_hash: ip, p_seconds: 3600 }),
      ]);
      const n30 = recent30 && !recent30.error ? Number(recent30.data) || 0 : 0;
      const nHour = recentHour && !recentHour.error ? Number(recentHour.data) || 0 : 0;
      if (n30 >= 1) return json({ ok: false, error: '提交太频繁，请 30 秒后再试' }, 429);
      if (nHour >= 10) return json({ ok: false, error: '今日留言次数已达上限，请稍后再试' }, 429);

      const ins = await rdb().rpc('insert_message', { p_nick: nick, p_rating: rating, p_content: content, p_ip_hash: ip });
      if (ins && !ins.error) return json({ ok: true, id: ins.data });
      return json({ ok: false, error: '保存失败，请稍后再试' }, 500);
    }

    if (op === 'msg/delete' && method === 'POST') {
      if (!ADMIN_TOKEN) return json({ ok: false, error: '管理接口未开启' }, 403);
      let body = {};
      try {
        const raw = event && event.body ? String(event.body) : '{}';
        const s = event && event.isBase64Encoded ? Buffer.from(raw, 'base64').toString('utf8') : raw;
        body = JSON.parse(s || '{}');
      } catch (e) {
        return json({ ok: false, error: '请求格式不正确' }, 400);
      }
      const token = String(body.token || '');
      const id = parseInt(body.id, 10);
      if (!id) return json({ ok: false, error: '缺少 id' }, 400);
      const a = Buffer.from(token);
      const b = Buffer.from(ADMIN_TOKEN);
      const same = a.length === b.length && crypto.timingSafeEqual(a, b);
      if (!same) return json({ ok: false, error: '口令不正确' }, 403);
      const r = await rdb().rpc('hide_message', { p_id: id });
      if (r && !r.error && r.data === true) return json({ ok: true });
      return json({ ok: false, error: '留言不存在或已删除' }, 404);
    }

    if (op === 'dl') {
      let target = String(qs.u || '');
      if (target) {
        let okHost = false;
        try {
          const m = target.match(/^https:\/\/([^\/]+)/i);
          if (m && DL_HOSTS.indexOf(m[1].toLowerCase()) !== -1) okHost = true;
        } catch (e) {
          okHost = false;
        }
        if (!okHost) return text('forbidden host', 403);
        await incrCounter('downloads'); // 校验通过才计数，保证统计准确
        return redirect(target);
      }
      await incrCounter('downloads');
      // 无 u：跳最新 Release 资产
      try {
        const v = await getVersionPayload();
        const latest = v.payload && v.payload.releases && v.payload.releases[0];
        const asset = latest && latest.assets && latest.assets[0];
        if (asset && asset.url) return redirect(asset.url);
      } catch (e) {
        /* 忽略，走默认 */
      }
      return redirect('https://github.com/' + GH_REPO + '/releases');
    }
  } catch (e) {
    return json({ error: (e && e.message) || String(e) }, 500);
  }

  return text('not found: ' + (op || '(empty)'), 404);
};
