// 小文件验证 + 分片上传 APK + 直下地址验证
const COS = require('cos-nodejs-sdk-v5');
const fs = require('fs');
const crypto = require('crypto');

const SECRET = {
  SecretId: process.env.TENCENTCLOUD_SECRETID,
  SecretKey: process.env.TENCENTCLOUD_SECRETKEY,
};
const BUCKET = '6172-artistic-prawn-d3g7qqqfce3010645-1347260185';
const REGION = 'ap-shanghai';
const ENV = 'artistic-prawn-d3g7qqqfce3010645';
const APPID = '1347260185';
const KEY = 'apk/QingSongScan-v1.4.22-51-release.apk';
const LOCAL = 'E:/workbuddy/QingSongScan-v1.4.22-51-release.apk';

const cos = new COS({ ...SECRET });

(async () => {
  // 1. 小文件验证
  const small = crypto.randomBytes(1024 * 512); // 512KB
  const r1 = await new Promise((res, rej) =>
    cos.putObject({ Bucket: BUCKET, Region: REGION, Key: 'apk/_probe.bin', Body: small },
      (e, d) => e ? rej(e) : res(d))).catch(e => ({ error: e }));
  console.log('small upload:', r1.error ? ('ERR ' + r1.error.message) : 'OK');

  // 2. 分片上传 APK
  const r2 = await new Promise((res, rej) =>
    cos.sliceUploadFile({
      Bucket: BUCKET, Region: REGION, Key: KEY,
      FilePath: LOCAL,
      ContentType: 'application/vnd.android.package-archive',
      SliceSize: 5 * 1024 * 1024,
      MaxRetry: 3,
    }, (e, d, p) => { if (e) rej(e); else if (p === 1) res(d); })).catch(e => ({ error: e }));
  if (r2.error) { console.log('slice upload ERR:', r2.error.message || r2.error); return; }
  console.log('slice upload OK, ETag:', r2.ETag);

  // 3. HEAD 确认对象存在与大小
  cos.headObject({ Bucket: BUCKET, Region: REGION, Key: KEY }, (err, data) => {
    if (err) { console.log('HEAD ERR:', err.statusCode, err.message); return; }
    console.log('object size:', data['Content-Length'], '| type:', data['Content-Type']);
    console.log('DIRECT_URL: https://' + ENV + '-' + APPID + '.tcloudbase.com/' + KEY);
    console.log('COS_DONE');
  });
})();
