// 上传 APK 到 TCB 存储并获取下载地址，验证国内直下速度
const cloudbase = require('@cloudbase/node-sdk');
const fs = require('fs');

const app = cloudbase.init({
  env: 'artistic-prawn-d3g7qqqfce3010645',
  secretId: process.env.TENCENTCLOUD_SECRETID,
  secretKey: process.env.TENCENTCLOUD_SECRETKEY,
});
const LOCAL = 'E:/workbuddy/QingSongScan-v1.4.22-51-release.apk';
const CLOUD_PATH = 'apk/QingSongScan-v1.4.22-51-release.apk';

(async () => {
  try {
    const stat = fs.statSync(LOCAL);
    console.log('local size:', stat.size);
    const up = await app.uploadFile({
      cloudPath: CLOUD_PATH,
      fileContent: fs.createReadStream(LOCAL),
    });
    console.log('upload ok, fileID:', up.fileID);

    const urlRes = await app.getTempFileURL({ fileList: [up.fileID] });
    const item = urlRes.fileList && urlRes.fileList[0];
    console.log('tempFileURL:', item && item.tempFileURL);
    console.log('downloadURL_DONE');
  } catch (e) {
    console.error('ERR:', e.message);
    process.exit(1);
  }
})();
