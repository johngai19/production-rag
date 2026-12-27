"""按顺序执行章节中的 Python 代码块（共享命名空间，类似 Notebook），
把每块的标准输出与紧随其后的 ```text 输出块逐字比对，生成重跑记录。

用法：python run_snippets.py <章节.md> <工作目录> <日志.md> [--skip N,M]
只执行以 ```python 开头的块；块中只有函数定义、没有顶层调用的，也会执行（用于确认可导入/可定义）。
带 `# 不执行` 或 `# Not executed` 注释的块跳过。
摘录块的首行标记中英双认：`# 摘自 <路径>` 与 `# From <路径>`。
"""
import contextlib, io, re, sys, os, time, traceback

def blocks(md):
    pat = re.compile(r'```(\w+)\n(.*?)```', re.S)
    out = [(m.group(1), m.group(2), m.start()) for m in pat.finditer(md)]
    return out

def main():
    chap, workdir, log = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])
    skip = set()
    if len(sys.argv) > 4 and sys.argv[4].startswith('--skip'):
        skip = {int(x) for x in sys.argv[5].split(',')}
    md = open(chap, encoding='utf-8').read()
    bl = blocks(md)
    os.chdir(workdir)
    sys.path.insert(0, os.path.join(workdir, 'src'))
    ns = {'__name__': '__snippet__'}
    lines = [f'# 代码片段重跑记录：{os.path.basename(chap)}', '', f'工作目录：{workdir}', f'时间：{time.strftime("%Y-%m-%d %H:%M:%S")}', '']
    n_ok = n_fail = n_match = n_mismatch = 0
    py_idx = 0
    for i, (lang, code, pos) in enumerate(bl):
        if lang != 'python':
            continue
        py_idx += 1
        line_no = md[:pos].count('\n') + 1
        expected = None
        end_of_block = pos + len('```' + lang + '\n' + code + '```')
        if i + 1 < len(bl) and bl[i + 1][0] == 'text' and not md[end_of_block:bl[i + 1][2]].strip():
            expected = bl[i + 1][1]
        lines.append(f'## 片段 {py_idx}（第 {line_no} 行）')
        if py_idx in skip or '# 不执行' in code or '# Not executed' in code:
            lines.append('跳过（标注为不执行或在跳过列表中）\n')
            continue
        first = code.lstrip().splitlines()[0]
        marker = next((m for m in ('# 摘自 ', '# From ') if first.startswith(m)), None)
        if marker is not None:
            rel_path = first[len(marker):].strip()
            src_path = os.path.join(workdir, rel_path)
            src = open(src_path, encoding='utf-8').read()
            body = [l for l in code.splitlines()[1:] if l.strip()]
            missing = [l for l in body if l.rstrip() not in src]
            if missing:
                n_fail += 1
                lines.append(f'状态：FAIL；摘录与仓库文件 {rel_path} 不一致，缺失行 {len(missing)}：')
                lines.append('```text\n' + '\n'.join(missing[:10]) + '\n```\n')
            else:
                n_ok += 1
                lines.append(f'状态：OK；摘录的 {len(body)} 行与仓库文件 {rel_path} 逐行一致\n')
            continue
        buf = io.StringIO()
        status = 'OK'
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(code, f'snippet{py_idx}', 'exec'), ns)
        except Exception:
            status = 'FAIL'
            buf.write('\n' + traceback.format_exc(limit=3))
        out = buf.getvalue()
        if status == 'OK':
            n_ok += 1
        else:
            n_fail += 1
        cmp = ''
        if expected is not None and status == 'OK':
            norm = lambda s: '\n'.join(l.rstrip() for l in s.strip().splitlines())
            if norm(out) == norm(expected):
                cmp = '输出与正文输出块逐字一致'
                n_match += 1
            else:
                cmp = '输出与正文输出块不一致'
                n_mismatch += 1
        lines.append(f'状态：{status}' + (f'；{cmp}' if cmp else '；正文无输出块'))
        lines.append('```text\n' + (out.strip() or '（无输出）') + '\n```\n')
    lines.insert(5, f'汇总：python 片段 {py_idx} 个，执行成功 {n_ok}，失败 {n_fail}；有输出块的片段中一致 {n_match}，不一致 {n_mismatch}\n')
    open(log, 'w', encoding='utf-8').write('\n'.join(lines))
    print(lines[5])

if __name__ == '__main__':
    main()
