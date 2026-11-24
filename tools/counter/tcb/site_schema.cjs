// 站点 API 的库表与函数：留言板 + GitHub Releases 缓存 + 浏览量计数（CommonJS）
// 用法：TENCENT_SECRET_ID=... TENCENT_SECRET_KEY=... node site_schema.cjs
const tcb = require('tencentcloud-sdk-nodejs-tcb');
const client = new tcb.tcb.v20180608.Client({
  credential: { secretId: process.env.TENCENT_SECRET_ID, secretKey: process.env.TENCENT_SECRET_KEY },
  region: 'ap-shanghai',
  profile: { httpProfile: { endpoint: 'tcb.tencentcloudapi.com' } },
});

const ENV = 'artistic-prawn-d3g7qqqfce3010645';

const STATEMENTS = [
  ['MSG_TABLE', `CREATE TABLE IF NOT EXISTS messages (
  id bigserial PRIMARY KEY,
  nick text NOT NULL,
  rating smallint NOT NULL DEFAULT 5,
  content text NOT NULL,
  ip_hash text NOT NULL DEFAULT '',
  created_at timestamptz NOT NULL DEFAULT now(),
  hidden boolean NOT NULL DEFAULT false
);`],
  ['MSG_IDX_TIME', 'CREATE INDEX IF NOT EXISTS messages_created_idx ON messages (id DESC);'],
  ['MSG_IDX_IP', 'CREATE INDEX IF NOT EXISTS messages_ip_time_idx ON messages (ip_hash, created_at DESC);'],
  ['GH_CACHE_TABLE', `CREATE TABLE IF NOT EXISTS gh_cache (
  k text PRIMARY KEY,
  payload jsonb NOT NULL,
  fetched_at timestamptz NOT NULL DEFAULT now()
);`],
  ['SEED_PAGEVIEWS', `INSERT INTO counter(id, count) VALUES ('pageviews', 0)
ON CONFLICT (id) DO NOTHING;`],
  ['FN_LIST', `CREATE OR REPLACE FUNCTION list_messages(p_page int, p_size int)
RETURNS json AS $$
DECLARE v_total int; v_pages int; v_items json;
BEGIN
  SELECT count(*) INTO v_total FROM messages WHERE hidden = false;
  v_pages := GREATEST(1, CEIL(v_total::numeric / GREATEST(1, LEAST(COALESCE(p_size, 10), 50))));
  IF COALESCE(p_page, 1) < 1 THEN p_page := 1; END IF;
  IF p_page > v_pages THEN p_page := v_pages; END IF;
  SELECT COALESCE(json_agg(t), '[]'::json) INTO v_items FROM (
    SELECT id, nick, rating, content,
           to_char(created_at AT TIME ZONE 'Asia/Shanghai', 'YYYY-MM-DD HH24:MI') AS created_at
    FROM messages WHERE hidden = false
    ORDER BY id DESC
    OFFSET (p_page - 1) * LEAST(COALESCE(p_size, 10), 50)
    LIMIT LEAST(COALESCE(p_size, 10), 50)
  ) t;
  RETURN json_build_object('items', v_items, 'total', v_total,
    'page', p_page, 'size', LEAST(COALESCE(p_size, 10), 50), 'pages', v_pages);
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;`],
  ['FN_INSERT', `CREATE OR REPLACE FUNCTION insert_message(p_nick text, p_rating int, p_content text, p_ip_hash text)
RETURNS bigint AS $$
DECLARE v_id bigint;
BEGIN
  INSERT INTO messages(nick, rating, content, ip_hash)
  VALUES (p_nick, GREATEST(1, LEAST(5, COALESCE(p_rating, 5))), p_content, COALESCE(p_ip_hash, ''))
  RETURNING id INTO v_id;
  RETURN v_id;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;`],
  ['FN_COUNT_RECENT', `CREATE OR REPLACE FUNCTION count_recent_msgs(p_ip_hash text, p_seconds int)
RETURNS int AS $$
DECLARE v int;
BEGIN
  SELECT count(*) INTO v FROM messages
  WHERE ip_hash = p_ip_hash AND created_at > now() - make_interval(secs => COALESCE(p_seconds, 60));
  RETURN v;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;`],
  ['FN_HIDE', `CREATE OR REPLACE FUNCTION hide_message(p_id bigint)
RETURNS boolean AS $$
BEGIN
  UPDATE messages SET hidden = true WHERE id = p_id AND hidden = false;
  RETURN FOUND;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;`],
  ['FN_UPSERT_CACHE', `CREATE OR REPLACE FUNCTION upsert_gh_cache(k text, payload jsonb)
RETURNS void AS $$
BEGIN
  INSERT INTO gh_cache(k, payload, fetched_at) VALUES (k, payload, now())
  ON CONFLICT (k) DO UPDATE SET payload = EXCLUDED.payload, fetched_at = now();
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;`],
  ['GRANT_SCHEMA', 'GRANT USAGE ON SCHEMA public TO anon, authenticated;'],
  ['GRANT_FN_LIST', 'GRANT EXECUTE ON FUNCTION list_messages(int, int) TO anon, authenticated, PUBLIC;'],
  ['GRANT_FN_INSERT', 'GRANT EXECUTE ON FUNCTION insert_message(text, int, text, text) TO anon, authenticated, PUBLIC;'],
  ['GRANT_FN_COUNT', 'GRANT EXECUTE ON FUNCTION count_recent_msgs(text, int) TO anon, authenticated, PUBLIC;'],
  ['GRANT_FN_HIDE', 'GRANT EXECUTE ON FUNCTION hide_message(bigint) TO anon, authenticated, PUBLIC;'],
  ['GRANT_FN_UPSERT', 'GRANT EXECUTE ON FUNCTION upsert_gh_cache(text, jsonb) TO anon, authenticated, PUBLIC;'],
];

(async () => {
  for (const [name, sql] of STATEMENTS) {
    try {
      const res = await client.ExecutePGSql({ EnvId: ENV, Sql: sql });
      const err = res && res.Error ? JSON.stringify(res.Error) : '';
      console.log(`${name}_OK${err ? ' err=' + err.slice(0, 200) : ''}`);
    } catch (e) {
      console.log(`${name}_FAIL code=${e.code || ''} msg=${(e.message || '').slice(0, 250)}`);
    }
  }
})();
