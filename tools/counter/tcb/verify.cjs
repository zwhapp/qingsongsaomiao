// 验证腾讯云凭据并列出已有 TCB 环境（CommonJS）。
// 用法：node verify.cjs   依赖 TENCENT_SECRET_ID / TENCENT_SECRET_KEY 环境变量
const tcb = require('tencentcloud-sdk-nodejs-tcb');

const secretId = process.env.TENCENT_SECRET_ID;
const secretKey = process.env.TENCENT_SECRET_KEY;

const client = new tcb.tcb.v20180608.Client({
  credential: { secretId, secretKey },
  region: 'ap-shanghai',
  profile: { httpProfile: { endpoint: 'tcb.tencentcloudapi.com' } },
});

(async () => {
  try {
    const res = await client.DescribeEnvs({});
    const envs = res.EnvList || [];
    console.log('AUTH_OK');
    console.log('ENV_COUNT=' + envs.length);
    for (const e of envs) {
      console.log(`ENV  id=${e.EnvId}  alias=${e.Alias || ''}  status=${e.Status}  payMode=${e.PayMode}`);
    }
  } catch (e) {
    console.log('AUTH_FAIL');
    console.log('CODE=' + (e.code || ''));
    console.log('MSG=' + (e.message || ''));
  }
})();
