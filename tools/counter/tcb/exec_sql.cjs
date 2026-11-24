// 用控制面 API ExecutePGSql 建表 + SECURITY DEFINER 自增函数 + 授权（CommonJS）
const tcb = require('tencentcloud-sdk-nodejs-tcb');
const client = new tcb.tcb.v20180608.Client({
  credential: { secretId: process.env.TENCENT_SECRET_ID, secretKey: process.env.TENCENT_SECRET_KEY },
  region: 'ap-shanghai',
  profile: { httpProfile: { endpoint: 'tcb.tencentcloudapi.com' } },
});

const ENV = 'artistic-prawn-d3g7qqqfce3010645';

const STATEMENTS = [
  ['TABLE', `CREATE TABLE IF NOT EXISTS counter (
  id text PRIMARY KEY,
  count integer NOT NULL DEFAULT 0
);`],
  ['FN', `CREATE OR REPLACE FUNCTION increment_counter(k text)
RETURNS integer AS $$
DECLARE v integer;
BEGIN
  INSERT INTO counter(id, count) VALUES (k, 1)
  ON CONFLICT(id) DO UPDATE SET count = counter.count + 1
  RETURNING count INTO v;
  RETURN v;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;`],
  ['GRANT_SCHEMA', 'GRANT USAGE ON SCHEMA public TO anon, authenticated;'],
  ['GRANT_TABLE', 'GRANT SELECT, INSERT, UPDATE ON TABLE counter TO anon, authenticated;'],
  ['GRANT_FN_EXEC', 'GRANT EXECUTE ON FUNCTION increment_counter(text) TO anon, authenticated;'],
  ['GRANT_FN_PUBLIC', 'GRANT EXECUTE ON FUNCTION increment_counter(text) TO PUBLIC;'],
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
