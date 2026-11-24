// 在 TCB 环境创建集合 counter（CommonJS）
const tcb = require('tencentcloud-sdk-nodejs-tcb');
const client = new tcb.tcb.v20180608.Client({
  credential: { secretId: process.env.TENCENT_SECRET_ID, secretKey: process.env.TENCENT_SECRET_KEY },
  region: 'ap-shanghai',
  profile: { httpProfile: { endpoint: 'tcb.tencentcloudapi.com' } },
});
(async () => {
  try {
    const res = await client.CreateTable({
      EnvId: 'artistic-prawn-d3g7qqqfce3010645',
      TableName: 'counter',
    });
    console.log('CREATE_TABLE_OK ' + JSON.stringify(res));
  } catch (e) {
    console.log('CREATE_TABLE_FAIL code=' + (e.code || '') + ' msg=' + (e.message || ''));
  }
})();
