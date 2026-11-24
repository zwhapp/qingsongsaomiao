// 探测静态托管桶内容与默认桶对象，验证国内直下链路速度
const COS = require('cos-nodejs-sdk-v5');

const SECRET = {
  SecretId: process.env.TENCENTCLOUD_SECRETID,
  SecretKey: process.env.TENCENTCLOUD_SECRETKEY,
};
const BUCKETS = [
  '8e4c-static-artistic-prawn-d3g7qqqfce3010645-1347260185',
  '6172-artistic-prawn-d3g7qqqfce3010645-1347260185',
];

(async () => {
  for (const b of BUCKETS) {
    await new Promise((resolve) => {
      const cos = new COS({ ...SECRET });
      cos.getBucket({ Bucket: b, Region: 'ap-shanghai', MaxKeys: 20 }, (err, data) => {
        if (err) { console.log(b.slice(0, 30), 'list ERR:', err.statusCode, (err.error || '').Code || err.message); resolve(); return; }
        console.log(b.slice(0, 40), '-> 对象数(前20):', (data.Contents || []).length);
        (data.Contents || []).slice(0, 10).forEach(o =>
          console.log('   ', o.Key, o.Size));
        resolve();
      });
    });
  }
  console.log('LIST_DONE');
})();
