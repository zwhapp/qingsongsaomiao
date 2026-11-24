const tcb = require('tencentcloud-sdk-nodejs-tcb');
const client = new tcb.tcb.v20180608.Client({
  credential: { secretId: process.env.TENCENT_SECRET_ID, secretKey: process.env.TENCENT_SECRET_KEY },
  region: 'ap-shanghai',
  profile: { httpProfile: { endpoint: 'tcb.tencentcloudapi.com' } },
});
(async () => {
  const res = await client.DescribeEnvs({});
  const e = (res.EnvList || [])[0] || {};
  console.log('ENV_ID=' + e.EnvId);
  console.log('APP_ID=' + e.AppId);
  console.log('FULL=' + JSON.stringify(e));
})().catch(e => console.log('ERR ' + e.message));
