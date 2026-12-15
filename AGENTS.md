# Agent 说明

编辑本仓库的 Markdown，尤其是 `MathNote/` 与 `MLNote/` 时，公式遵守下面的规则。Cursor 另见 `.cursor/rules/markdown-math.mdc`，GitHub Copilot 另见 `.github/instructions/markdown-math.instructions.md`。三处内容一致。

# Markdown 公式

公式要同时能在 GitHub、Cursor、VS Code 中渲染。

## 定界符

- 行内只用 `$...$`。`$` 左右必须各有一个空格。汉字、中文标点、英文括号贴着 `$` 都不会渲染：`$I$为单位`、`即$P=I$`、`($x$)` 要写成 `$I$ 为单位`、`即 $P=I$`、`( $x$ )`。同一行里有一对没配上，后面的公式也会一起失败。
- 单行独立公式用 `$$`，两个 `$$` 各自独占一行，前后各留一个空行。等号和加号写在公式同一行里；只含 `=` 的一行会被 GitHub 当成标题下划线。
- 含换行 `\\` 或 `\begin{...}`（`aligned`、`bmatrix`、`cases`、`vmatrix` 等）的公式放进 `math` 代码块，不要放进 `$$`。
- 不要用 `\(...\)` 或 `\[...\]`。

## `$` 与 `$$` 里禁止的写法

GitHub 会先按 Markdown 转义，再交给公式引擎：

- `\\` 会变成 `\`，多行公式因此断掉。
- `\!` `\,` `\;` `\:` 会变成 `!` `,` `;` `:`。`\!\left` 会直接解析失败，并连后面的公式一起坏掉。这些间距直接删掉。
- `\{` `\}` 改成 `\lbrace` `\rbrace`。
- `\\[2pt]` 改成 `\\`，并且只能出现在 `math` 代码块里。

## 竖线与命令

- 绝对值写 `\vert x\vert`，范数写 `\Vert x\Vert`。不要写 `|x|` 或 `\|x\|`，竖线会被当成表格分隔符。
- `\vert`、`\Vert` 后面若是字母，必须加空格，否则会粘成非法命令：写 `\vert x\vert`，不要写 `\vertx\vert`。
- 用 `\mathrm{}`，不用 `\operatorname{}`。
- 多行对齐用 `\begin{aligned}`，不用 `align`、`equation`、`gather`。

```math
\begin{aligned}
PE(pos,2i) &= \sin(pos\cdot\omega_i),\\
PE(pos,2i+1) &= \cos(pos\cdot\omega_i)
\end{aligned}
```

## 公式符号说明要求

- 第一次出现的数学符号，一定需要在下方说明其含义，避免读者无法理解。

# 专有名词

专有名词需同时标明英文和中文，避免由于翻译而导致的歧义，例如同一术语中文翻译不同，或不同术语有相同中文等情况。

# 公式推导

公式推导需要说明每一步的意图，需要有逻辑性，例如清晰说明因为某条件，所以某行为、某结论或某步骤。