// 只读探测：当前密钥能否访问腾讯云 COS，是否已有可用 bucket
const COS = require('cos-nodejs-sdk-v5');

const cos = new COS({
  SecretId: process.env.TENCENTCLOUD_SECRETID,
  SecretKey: process.env.TENCENTCLOUD_SECRETKEY,
});

cos.getService((err, data) => {
  if (err) {
    console.log('COS_ERR:', err.error || err.message, '| code:', err.statusCode || err.code);
    console.log('COS_PROBE_DONE');
    return;
  }
  console.log('COS 可访问，bucket 数:', data.Buckets ? data.Buckets.length : 0);
  (data.Buckets || []).forEach(b => {
    console.log(' -', b.Name, '|', b.Region, '| 创建:', b.CreationDate);
  });
  console.log('COS_PROBE_DONE');
});
