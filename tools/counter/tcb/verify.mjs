// 验证腾讯云凭据并列出已有 TCB 环境。
// 用法：node verify.mjs
// 环境变量：TENCENT_SECRET_ID / TENCENT_SECRET_KEY
import tcb from 'tencentcloud-sdk-nodejs-tcb';

const { tcb: TcbClient } = tcb;

const secretId = process.env.TENCENT_SECRET_ID;
const secretKey = process.env.TENCENT_SECRET_KEY;

const client = new TcbClient({
  credential: { secretId, secretKey },
  region: 'ap-shanghai',
  profile: { httpProfile: { endpoint: 'tcb.tencentcloudapi.com' } },
});

async function main() {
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
    console.log('CODE=' + (e.code || e.message));
    console.log('MSG=' + (e.message || ''));
  }
}

main();
