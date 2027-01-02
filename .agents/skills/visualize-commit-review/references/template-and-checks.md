# 커밋 시각화 리뷰 템플릿과 검증 가이드

`visualize-commit-review` 실행 시 반복 발생하는 레이아웃 오류와 링크 형식을 미리 막기 위한 참고서다.

## GitHub 링크 형식

원격 주소가 `git@github.com:<owner>/<repo>.git` 또는 `https://github.com/<owner>/<repo>.git`이면 아래 형식을 사용한다. 파일 경로에 공백이나 한글이 있으면 URL 인코딩한다.

- 단일 커밋: `https://github.com/<owner>/<repo>/commit/<full_sha>`
- 변경 비교: `https://github.com/<owner>/<repo>/compare/<base_sha>...<head_sha>`
- 파일 보기: `https://github.com/<owner>/<repo>/blob/<full_sha>/<encoded_path>`

## 한국어 타이포그래피와 파일 표 CSS 기본값

`.src.html`의 `<style>`에 아래 규칙을 넣으면 한글 어절 깨짐과 긴 ROS 패키지 경로 넘침을 막을 수 있다.

```css
h1,h2,h3,td,th,figcaption,.lead,.bay,.seg,.hcard{word-break:keep-all;overflow-wrap:anywhere}
body{font-variant-numeric:tabular-nums}
.ve-table td,.ve-table th{white-space:normal;vertical-align:top;line-height:1.55}
.ve-table table{table-layout:fixed;min-width:740px}
.ve-table td a{display:block;font-family:var(--mono);overflow-wrap:anywhere;word-break:normal}
.ve-table th:first-child{width:28%}
.ve-table th:nth-child(2){width:22%}
.ve-table th:nth-child(3){width:30%}
.ve-table small{overflow-wrap:anywhere;word-break:normal}
.matrix{overflow:auto}
```

파일 셀은 경로의 `/` 뒤에 `<wbr>`을 넣어 자연스럽게 줄바꿈한다.

```html
<td>
  <small>수정 · +152 −23 · src/<wbr>multi_ppp_application/<wbr>multi_ppp_application</small>
  <a href="https://github.com/OWNER/REPO/blob/FULL_SHA/path/to/file.py">file.py</a>
</td>
```

## 자주 걸리는 시각 검증 오류 예방법

| 렌더 오류 | 원인 | 해결 방법 |
| --- | --- | --- |
| `<ve-bars>: "..." is longer than 6 characters` | 값+단위 문자열이 6자를 넘음 | 소수 자릿수를 줄이거나 `%` 등 짧은 단위로 바꾼다. |
| `a diagram label renders at < 12px` | 좁은 4열 `.kpi` 안에 `<ve-bars>`를 넣음 | `.kpis`를 2열(`repeat(2, minmax(0, 1fr))`)로 넓히거나 KPI 카드에는 텍스트 보조 라벨만 두고 막대 차트는 별도 폭 넓은 그림으로 뺀다. |
| `label crossed by a line` | `.ve-tag`(좌측 정렬) 또는 `.ve-axis-t`(가운데 정렬)가 격자선·보조선·치수 보조선과 겹침 | Y축 숫자는 축선 왼쪽으로 20 이상 띄우고, 주석 라벨은 격자선 사이 빈 영역에 둔다. 치수선 보조선은 텍스트 위·아래를 침범하지 않게 길이를 줄인다. |
| `<ve-flow>` 간선 교차 또는 `sub` 넘침 | 대각선·장거리 간선이나 긴 `sub` 문자열 | 노드를 인접 격자(상하좌우 이웃) 중심으로 배치해 직교 간선만 쓰고, `sub`는 12자 안팎으로 줄인다. |
| 미니 SVG 박스 글자 넘침 | `.case`의 `rect` 폭보다 텍스트가 김 | `viewBox="0 0 240 84"` 기준 14px 폰트로 박스 폭을 넉넉히 잡거나 라벨을 축약한다. |

## 시각 검증 환경 대응

WSL/Linux에서 `render.mjs`가 `libnspr4.so` 등을 찾지 못해 `Visual check skipped`를 출력하면 다음 순서로 확인한다.

1. 로컬 임시 라이브러리·폰트 경로(예: `/tmp/ve653e/usr/lib/x86_64-linux-gnu`, `/tmp/ve653e/fontconfig.xml`)가 이미 있는지 확인한다.
2. 존재하면 환경 변수를 붙여 실행한다.
   ```bash
   LD_LIBRARY_PATH=/tmp/ve653e/usr/lib/x86_64-linux-gnu \
   FONTCONFIG_FILE=/tmp/ve653e/fontconfig.xml \
   node ~/.codex/skills/visual-explainer/kit/render.mjs ~/.agents/diagrams/<이름>.src.html
   ```
3. 환경이 없어 시각 검사를 실행하지 못한 경우, 임의로 우회하지 말고 HTML 생성 결과와 시각 검사 미수행 사유를 보고한다.

## 대표 참고 사례

- 단일 커밋 실측·예외 차단 리뷰: `~/.agents/diagrams/653-e-cancel-cfc6aed.src.html`
- 다중 커밋 범위(A~C, 17개 파일) 리뷰: `~/.agents/diagrams/653-arm-cb3913a.src.html`
