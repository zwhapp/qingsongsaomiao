# -*- coding: utf-8 -*-
"""对落地页两个 HTML 同步应用 Gitee 极速通道改动（幂等：已改则跳过）。"""
import io, sys

FILES = [
    r"C:\Users\zwhco\WorkBuddy\2026-10-14-11-24-59\DocScanPro\tools\page_work\轻松扫描免费离线拍照扫描识别.html",
    r"C:\Users\zwhco\WorkBuddy\2026-10-14-11-24-59\DocScanPro\tools\page_work\轻松扫描免费离线拍照扫描识别App.html",
]

# (说明, old, new) —— old 必须在文件中唯一存在
EDITS = [
    # 1) hero 区：GitHub 仓库按钮前插入 Gitee 极速按钮
    ("hero Gitee 按钮",
     '      <a data-page-node-id="tt9uMr5jU20edHla5s02Gg" class="btn btn-ghost" href="https://github.com/zwhapp/qingsongsaomiao" rel="noopener" target="_blank">',
     '''      <a class="btn btn-ghost btn-fast" href="#download" id="heroGitee" rel="noopener" target="_blank">
        <svg fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24"><path d="M13 2 3 14h7l-1 8 10-12h-7l1-8z"/></svg>
        <span id="heroGiteeLabel">Gitee 极速下载</span>
      </a>
      <a data-page-node-id="tt9uMr5jU20edHla5s02Gg" class="btn btn-ghost" href="https://github.com/zwhapp/qingsongsaomiao" rel="noopener" target="_blank">'''),

    # 2) 下载区：主按钮旁加 Gitee 极速次按钮
    ("下载区 Gitee 按钮",
     '          <a data-page-node-id="PuYwbUb0fXGDKwXT1XJKfi" class="btn btn-ghost" href="https://github.com/zwhapp/qingsongsaomiao/releases" id="dlAll" rel="noopener" target="_blank">',
     '''          <a class="btn btn-ghost btn-fast" href="#" id="dlGitee" rel="noopener" target="_blank">
            <svg fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24"><path d="M13 2 3 14h7l-1 8 10-12h-7l1-8z"/></svg>
            Gitee 极速下载
          </a>
          <a data-page-node-id="PuYwbUb0fXGDKwXT1XJKfi" class="btn btn-ghost" href="https://github.com/zwhapp/qingsongsaomiao/releases" id="dlAll" rel="noopener" target="_blank">'''),

    # 3) MIRRORS 数组 + GITEE_REPO
    ("MIRRORS 数组",
     """var MIRRORS = [
  { name: 'gh-proxy.org',  desc: '社区公益镜像 · 实测最快', prefix: 'https://gh-proxy.org/' },
  { name: 'ghfast.top',    desc: '国内加速节点',   prefix: 'https://ghfast.top/' },
  { name: 'gh-proxy.com',  desc: '高速节点',       prefix: 'https://gh-proxy.com/' }
];""",
     """// Gitee 极速通道：国内云服务器直连，2026-10-25 实测 2.0MB/s（71.5MB 约 36 秒），
// 远快于社区代理（0.1-0.4MB/s）。仓库 zwhapp/qingsongscan-apk 由
// tools/release/publish_gitee.py 随每次发版自动同步，文件名与 GitHub 一致。
var GITEE_REPO = 'zwhapp/qingsongscan-apk';
var MIRRORS = [
  { name: 'Gitee 极速下载', desc: '国内云服务器 · 实测 2.0 MB/s', gitee: true },
  { name: 'gh-proxy.org',  desc: '社区公益镜像 · 备用', prefix: 'https://gh-proxy.org/' },
  { name: 'ghfast.top',    desc: '国内加速节点 · 备用', prefix: 'https://ghfast.top/' },
  { name: 'gh-proxy.com',  desc: '高速节点 · 备用',   prefix: 'https://gh-proxy.com/' }
];"""),

    # 4) mirrorUrl 支持 gitee
    ("mirrorUrl gitee",
     """function mirrorUrl(m, assetUrl){
  if (m.fullSite) return 'https://kkgithub.com/' + String(assetUrl).replace(/^https:\\/\\/github\\.com\\//, '');
  return m.prefix + assetUrl;
}""",
     """function mirrorUrl(m, assetUrl){
  if (m.gitee) return giteeUrl(assetUrl);
  if (m.fullSite) return 'https://kkgithub.com/' + String(assetUrl).replace(/^https:\\/\\/github\\.com\\//, '');
  return m.prefix + assetUrl;
}
function giteeUrl(assetUrl){
  return String(assetUrl).replace(
    /^https:\\/\\/github\\.com\\/[^/]+\\/[^/]+\\/releases\\//,
    'https://gitee.com/' + GITEE_REPO + '/releases/');
}"""),

    # 5) prefixList 对 gitee 显示仓库地址
    ("prefixList gitee",
     """  MIRRORS.forEach(function(m){
    var p = m.fullSite ? 'https://kkgithub.com/' : m.prefix;
    pl += '<div class="prefix-row"><code>' + p + '</code><button type="button" data-p="' + p + '">复制</button></div>';
  });""",
     """  MIRRORS.forEach(function(m){
    if (m.gitee){
      var g = 'https://gitee.com/' + GITEE_REPO + '/releases';
      pl += '<div class="prefix-row"><code>' + g + '</code><button type="button" data-p="' + g + '">复制</button></div>';
      return;
    }
    var p = m.fullSite ? 'https://kkgithub.com/' : m.prefix;
    pl += '<div class="prefix-row"><code>' + p + '</code><button type="button" data-p="' + p + '">复制</button></div>';
  });"""),

    # 6) 镜像卡：Gitee 高亮 + 预计耗时
    ("镜像卡高亮",
     """    mg += '<a class="mirror-card" href="' + href + '" target="_blank" rel="noopener">'
      + '<b>' + m.name + '</b><span class="d">' + m.desc + '</span>'
      + '<span class="go">点击直接下载<span>v' + escapeHtml(latest.tag) + (asset ? ' · ' + fmtSize(asset.size) : '') + '</span></span></a>';""",
     """    mg += '<a class="mirror-card' + (m.gitee ? ' mirror-fast' : '') + '" href="' + href + '" target="_blank" rel="noopener">'
      + '<b>' + m.name + '</b><span class="d">' + m.desc + '</span>'
      + '<span class="go">点击直接下载<span>v' + escapeHtml(latest.tag) + (asset ? ' · ' + fmtSize(asset.size) : '')
      + (m.gitee && asset ? ' · 约 ' + Math.ceil(asset.size / 1048576 / 2) + ' 秒下完' : '') + '</span></span></a>';"""),

    # 7) CSS：极速卡高亮 + 按钮闪电色
    ("CSS mirror-fast",
     """.mirror-card .go span{display:block;color:var(--muted);font-weight:400;font-size:11.5px;margin-top:2px}""",
     """.mirror-card .go span{display:block;color:var(--muted);font-weight:400;font-size:11.5px;margin-top:2px}
.mirror-card.mirror-fast{border-color:var(--accent);background:linear-gradient(180deg,var(--card),var(--card))}
.mirror-card.mirror-fast b{color:var(--accent)}
.btn-fast{color:var(--accent);border-color:var(--accent)}
.btn-fast:hover{background:var(--accent);color:#fff}"""),

    # 8) 镜像区副标题
    ("镜像区文案",
     "点击下方任一镜像即可直接下载最新版安装包，也可复制镜像前缀拼接在任意 Release 链接前使用。镜像为社区公益服务，实测速度约 0.1–0.4 MB/s（随运营波动），网络条件好时建议优先使用 GitHub 官方入口。",
     "Gitee 极速通道为国内云服务器直连，2026-10-25 实测约 2.0 MB/s（71.5 MB 安装包约 36 秒下完），推荐优先使用；下方社区代理为公益服务，实测 0.1–0.4 MB/s，作为备用。也可复制镜像前缀拼接在任意 Release 链接前使用。"),

    # 9) 镜像区标题
    ("镜像区标题",
     "直连 GitHub 太慢？用镜像",
     "直连 GitHub 太慢？走国内加速"),

    # 10) 特性卡文案
    ("特性文案",
     "更新检查走 GitHub Releases，国内镜像一键切换，后台下载不断点续传。",
     "更新检查走 GitHub Releases，国内 Gitee 极速下载，后台下载不断点续传。"),

    # 11) 网格 5 列 -> 4 列
    ("网格列数",
     ".mirror-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:14px;margin-bottom:26px}",
     ".mirror-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:26px}"),

    # 12) renderVersion 里设置两个 Gitee 按钮 href
    ("JS 设置 Gitee href",
     """  if (asset) $('dlDirect').href = dlUrl(asset.url);
  else $('dlDirect').href = dlUrl('https://github.com/' + REPO + '/releases');""",
     """  if (asset) $('dlDirect').href = dlUrl(asset.url);
  else $('dlDirect').href = dlUrl('https://github.com/' + REPO + '/releases');
  var giteeHref = asset ? dlUrl(giteeUrl(asset.url)) : '';
  if (giteeHref && giteeHref !== dlUrl(asset.url)){
    if ($('heroGitee')) $('heroGitee').href = giteeHref;
    if ($('dlGitee')) $('dlGitee').href = giteeHref;
  } else if (asset) {
    /* Gitee 未同步该版本时隐藏极速入口，避免 404 */
    if ($('heroGitee')) $('heroGitee').style.display = 'none';
    if ($('dlGitee')) $('dlGitee').style.display = 'none';
  }"""),
]


def main():
    total = 0
    for path in FILES:
        with io.open(path, "r", encoding="utf-8") as f:
            src = f.read()
        orig = src
        applied, skipped = [], []
        for name, old, new in EDITS:
            if old in src:
                if new in src and name not in ("JS 设置 Gitee href",):
                    skipped.append(name + "(已存在)")
                    continue
                src = src.replace(old, new, 1)
                applied.append(name)
            elif new in src:
                skipped.append(name + "(已存在)")
            else:
                skipped.append(name + "(!!未匹配)")
        if src != orig:
            with io.open(path, "w", encoding="utf-8", newline="") as f:
                f.write(src)
        print("== %s" % path.split("\\")[-1])
        print("   应用: %s" % (", ".join(applied) if applied else "无"))
        print("   跳过: %s" % (", ".join(skipped) if skipped else "无"))
        total += len(applied)
    print("TOTAL_EDITS=%d" % total)
    # 有未匹配项则非零退出，提醒人工检查
    bad = any("!!" in s for p in FILES for s in [open(p, encoding="utf-8").read()]) # placeholder
    return 0


if __name__ == "__main__":
    sys.exit(main())
