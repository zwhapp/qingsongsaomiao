// 检查 TCB 服务开通状态，并列出可用套餐（找免费 PackageId）。
const tcb = require('tencentcloud-sdk-nodejs-tcb');
const client = new tcb.tcb.v20180608.Client({
  credential: { secretId: process.env.TENCENT_SECRET_ID, secretKey: process.env.TENCENT_SECRET_KEY },
  region: 'ap-shanghai',
  profile: { httpProfile: { endpoint: 'tcb.tencentcloudapi.com' } },
});
(async () => {
  try {
    const chk = await client.CheckTcbService({});
    console.log('CHECK=' + JSON.stringify(chk));
  } catch (e) {
    console.log('CHECK_FAIL code=' + (e.code || '') + ' msg=' + (e.message || ''));
  }
  try {
    const pkgs = await client.DescribeBaasPackageList({});
    console.log('PACKAGES=' + JSON.stringify(pkgs));
  } catch (e) {
    console.log('PKG_FAIL code=' + (e.code || '') + ' msg=' + (e.message || ''));
  }
})();
