// 尝试开通 TCB 服务并创建环境（CommonJS）。
// 依赖 TENCENT_SECRET_ID / TENCENT_SECRET_KEY
const tcb = require('tencentcloud-sdk-nodejs-tcb');

const client = new tcb.tcb.v20180608.Client({
  credential: { secretId: process.env.TENCENT_SECRET_ID, secretKey: process.env.TENCENT_SECRET_KEY },
  region: 'ap-shanghai',
  profile: { httpProfile: { endpoint: 'tcb.tencentcloudapi.com' } },
});

(async () => {
  const envId = 'qingsong-counter';
  try {
    const res = await client.CreateEnv({
      EnvId: envId,
      Source: 'qcloud',
      Alias: 'qingsong-dl-counter',
      PayMode: 0, // 0=按量计费
    });
    console.log('CREATE_ENV_OK');
    console.log('ENV_ID=' + (res.EnvId || envId));
    console.log('RESULT=' + JSON.stringify(res));
  } catch (e) {
    console.log('CREATE_ENV_FAIL');
    console.log('CODE=' + (e.code || ''));
    console.log('MSG=' + (e.message || ''));
  }
})();
