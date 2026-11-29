#!/usr/bin/env node
/**
 * chiguhagu の単語データ (src/words.js) をルール定義 (rules.json) と元辞書から生成する。
 *
 * 入力:
 *   wordlist/rules.json                選別・タグ付けルール
 *   ../itsudoko-bot/wordlist/sources/  教育基本語彙DB・評価極性辞書・学年別漢字配当表
 * 出力:
 *   src/words.js                       アプリが読み込む語彙データ
 *   wordlist/report.md                 選別結果の集計・組み合わせ数・生成サンプル
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..');

const MARKS = /[×△▲〈〉《》]/g;
const NOTE = /（[^）]*）/g;
const KANJI = /[一-龥]/;

const GODAN = {
  う: 'った', つ: 'った', る: 'った', く: 'いた', ぐ: 'いだ',
  す: 'した', ぬ: 'んだ', ぶ: 'んだ', む: 'んだ',
};

const clean = (s) => s.replace(NOTE, '').replace(MARKS, '').trim();
const cmp = (a, b) => (a < b ? -1 : a > b ? 1 : 0);

function spellings(row) {
  return [...row['表記'].split('・').map(clean).filter(Boolean), row['見出し']];
}

function display(row) {
  const first = row['表記'] ? clean(row['表記'].split('・')[0]) : '';
  if (!first || /[A-Za-z〔〕←～＾]/.test(row['表記'])) return row['見出し'];
  return first;
}

function past(word, pos) {
  if (pos.startsWith('五')) {
    if (word.endsWith('行く') || word.endsWith('いく')) return word.slice(0, -1) + 'った';
    return word.slice(0, -1) + (GODAN[word.at(-1)] ?? '?');
  }
  if (pos.startsWith('上一') || pos.startsWith('下一')) return word.slice(0, -1) + 'た';
  if (pos.startsWith('サ変')) return word.slice(0, -2) + (word.endsWith('ずる') ? 'じた' : 'した');
  if (pos.startsWith('カ変')) return word.slice(0, -2) + 'きた';
  return '';
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = '';
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      row.push(field);
      field = '';
    } else if (ch === '\r' || ch === '\n') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      row.push(field);
      field = '';
      if (row.length > 1 || row[0] !== '') rows.push(row);
      row = [];
    } else {
      field += ch;
    }
  }
  if (field !== '' || row.length > 0) {
    row.push(field);
    rows.push(row);
  }

  const [header, ...body] = rows;
  return body.map((cols) => Object.fromEntries(header.map((h, i) => [h, cols[i] ?? ''])));
}

function loadNegative(src) {
  const neg = new Map();
  for (const line of fs.readFileSync(path.join(src, 'pn_noun.tsv'), 'utf8').split(/\r?\n/)) {
    const p = line.split('\t');
    if (p.length >= 2 && p[1].includes('n')) {
      const k = p[0].replace(/^"+|"+$/g, '');
      if (!neg.has(k)) neg.set(k, `名詞編 ${p[1]}`);
    }
  }
  for (const line of fs.readFileSync(path.join(src, 'pn_yougen.tsv'), 'utf8').split(/\r?\n/)) {
    const p = line.split('\t');
    if (p.length >= 2 && p[0].startsWith('ネガ')) {
      const w = p[1].replace(/ /g, '').replace(/(だ|です|と|の|な)$/, '');
      if (!neg.has(w)) neg.set(w, `用言編 ${p[0]}`);
    }
  }
  return neg;
}

function extractNouns(rows, sc, schoolKanji, neg, useKanjiRule, slot) {
  const codes = sc['分類'];
  const exCodes = sc['除外する分類'] ?? {};
  const exWords = new Set(sc['除外する語'] ?? []);
  const minFreq = sc['出現数の下限'] ?? 0;
  const oneCharCodes = new Set(sc['1文字の語を除く分類'] ?? []);

  const found = new Map();
  for (const r of rows) {
    const pos = r['品詞'];
    if (!pos.startsWith('名')) continue;
    const hit = [...new Set(r.codes.map((c) => c.slice(0, 6)).filter((c) => c in codes))].sort(cmp);
    if (!hit.length) continue;

    const word = display(r);
    const key = `${word}\0${r['見出し']}\0${pos}`;
    const freq = Number.parseInt(r['出現数'] || '0', 10);
    if (found.has(key)) {
      const it = found.get(key);
      for (const h of hit) it.hit.add(h);
      it.freq = Math.max(it.freq, freq);
      continue;
    }
    const negHit = spellings(r).find((v) => neg.has(v));
    found.set(key, {
      word,
      yomi: r['見出し'],
      goshu: r['語種'],
      hit: new Set(hit),
      freq,
      neg: negHit ? neg.get(negHit) : '',
    });
  }

  const wago1Char = new Set(
    [...found.values()].filter((it) => it.word.length === 1 && it.goshu === 'W').map((it) => it.word),
  );

  const sorted = [...found.values()].sort((a, b) => {
    const ah = [...a.hit].sort(cmp)[0];
    const bh = [...b.hit].sort(cmp)[0];
    return cmp(ah, bh) || cmp(a.yomi, b.yomi);
  });

  const accepted = [];
  const seenWords = new Set();
  for (const it of sorted) {
    if (exWords.has(it.word) || exWords.has(`${it.word}（${it.yomi}）`)) continue;
    if ([...it.hit].some((c) => c in exCodes)) continue;
    if (useKanjiRule && [...it.word].some((ch) => KANJI.test(ch) && !schoolKanji.has(ch))) continue;
    if (it.freq < minFreq) continue;
    if (it.word.length === 1 && [...it.hit].every((c) => oneCharCodes.has(c))) continue;
    if (it.neg) continue;
    if (it.word.length === 1 && slot === 'いつ' && it.hit.has('1.1632')) continue;
    if (it.word.length === 1 && it.goshu === 'K' && wago1Char.has(it.word)) continue;
    if (seenWords.has(it.word)) continue;
    seenWords.add(it.word);
    accepted.push(it);
  }
  return accepted;
}

function assignObjectTags(item, sc) {
  const overrides = sc['タグ上書き'] ?? {};
  if (item.word in overrides) return [...overrides[item.word]];
  const codeTags = sc['分類タグ'] ?? {};
  const tags = [];
  for (const c of [...item.hit].sort(cmp)) {
    for (const t of codeTags[c] ?? []) {
      if (!tags.includes(t)) tags.push(t);
    }
  }
  return tags.length ? tags : [...(sc['デフォルトタグ'] ?? ['小物'])];
}

function extractVerbs(rows, sc, neg) {
  const targetMap = sc['対象タグ'];
  const dbVerbs = new Map();
  for (const r of rows) {
    const pos = r['品詞'];
    if (!/^(五|上一|下一|サ変|カ変).*他/.test(pos)) continue;
    const w = display(r);
    if (!(w in targetMap)) continue;
    if (spellings(r).some((v) => neg.has(v))) {
      throw new Error(`ネガティブ語に該当する動詞が指定されています: ${w}`);
    }
    if (!dbVerbs.has(w)) dbVerbs.set(w, pos);
  }

  const missing = Object.keys(targetMap).filter((w) => !dbVerbs.has(w));
  if (missing.length) {
    throw new Error(`元データ（対象学年・他動詞）に見つからない動詞: ${missing.join(', ')}`);
  }

  return Object.entries(targetMap).map(([w, tags]) => {
    const entry = { 辞書形: w, 過去形: past(w, dbVerbs.get(w)) };
    if (tags !== null) entry.対象 = tags;
    return entry;
  });
}

function compatibleVerbs(obj, verbs) {
  const objTags = new Set(obj.タグ);
  return verbs.filter((v) => !v.対象 || v.対象.some((t) => objTags.has(t)));
}

// レポート用の決定的な簡易擬似乱数 (mulberry32)
function createRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function main() {
  const rules = JSON.parse(fs.readFileSync(path.join(HERE, 'rules.json'), 'utf8'));
  const src = path.resolve(ROOT, rules['ソースディレクトリ']);
  const grades = new Set(rules['学年']);
  const kanjiSlots = new Set(rules['小学校で習わない漢字を除く要素']);

  const schoolKanji = new Set(
    fs.readFileSync(path.join(src, 'gakunen_kanji.tsv'), 'utf8')
      .split(/\r?\n/)
      .filter((line) => line.includes('\t'))
      .map((line) => line.split('\t')[1]),
  );
  const neg = loadNegative(src);

  const csvBytes = fs.readFileSync(path.join(src, 'kyoikukihongoi_2009B.csv'));
  const csvText = new TextDecoder('shift-jis').decode(csvBytes);
  const allRows = parseCsv(csvText);
  for (const r of allRows) {
    r.codes = [];
    for (let i = 1; i <= 10; i++) {
      if (r[`分類番号${i}`]) r.codes.push(r[`分類番号${i}`]);
    }
  }
  const rows = allRows.filter((r) => grades.has(r['語彙配当']));

  const el = rules['要素'];

  // いつ
  const itsuItems = extractNouns(rows, el['いつ'], schoolKanji, neg, kanjiSlots.has('いつ'), 'いつ');
  const dictCodes = new Set(el['いつ']['文末を辞書形にする分類']);
  const dictWords = new Set(el['いつ']['文末を辞書形にする語']);
  const itsu = itsuItems.map((it) => ({
    語: it.word,
    文末: [...it.hit].some((c) => dictCodes.has(c)) || dictWords.has(it.word) ? '辞書形' : '過去形',
  }));

  // どこ / 誰が
  const doko = extractNouns(rows, el['どこ'], schoolKanji, neg, kanjiSlots.has('どこ'), 'どこ').map((it) => it.word);
  const dare = extractNouns(rows, el['誰が'], schoolKanji, neg, kanjiSlots.has('誰が'), '誰が').map((it) => it.word);

  // 何を（タグ付き）
  const naniItems = extractNouns(rows, el['何を'], schoolKanji, neg, kanjiSlots.has('何を'), '何を');
  const nani = naniItems.map((it) => ({ 語: it.word, タグ: assignObjectTags(it, el['何を']) }));

  // どうした（対象タグ付き）
  const doushita = extractVerbs(rows, el['どうした'], neg);

  for (const obj of nani) {
    if (!compatibleVerbs(obj, doushita).length) {
      throw new Error(`対応する動詞がない「何を」: ${JSON.stringify(obj)}`);
    }
  }

  // src/words.js を出力
  const jsLines = [
    '// このファイルは wordlist/build_words.js で自動生成されます。',
    'export const WORDS = {',
    `  いつ: ${JSON.stringify(itsu)},`,
    `  どこ: ${JSON.stringify(doko)},`,
    `  誰が: ${JSON.stringify(dare)},`,
    `  何を: ${JSON.stringify(nani)},`,
    `  どうした: ${JSON.stringify(doushita)},`,
    '};',
    '',
  ];
  fs.writeFileSync(path.join(ROOT, 'src/words.js'), jsLines.join('\n'), 'utf8');

  // レポート作成
  const pairCount = nani.reduce((sum, obj) => sum + compatibleVerbs(obj, doushita).length, 0);
  const totalCount = itsu.length * doko.length * dare.length * pairCount;

  const rand = createRng(42);
  const pick = (list) => list[Math.floor(rand() * list.length)];
  const samples = Array.from({ length: 30 }, () => {
    const i = pick(itsu);
    const o = pick(nani);
    const v = pick(compatibleVerbs(o, doushita))[i.文末];
    return `- ${i.語}、${pick(doko)}で、${pick(dare)}が、${o.語}を、${v}らしいよ。`;
  });

  const byTag = new Map();
  for (const obj of nani) {
    for (const t of obj.タグ) {
      if (!byTag.has(t)) byTag.set(t, []);
      byTag.get(t).push(obj.語);
    }
  }
  const tagRows = [...byTag.entries()]
    .sort((a, b) => b[1].length - a[1].length)
    .map(([t, ws]) => `| ${t} | ${ws.length} | ${ws.join('、')} |`);

  const report = [
    '# 単語リスト生成レポート',
    '',
    '## 語数・組み合わせ数',
    `- いつ：${itsu.length} 語`,
    `- どこ：${doko.length} 語`,
    `- 誰が：${dare.length} 語`,
    `- 何を：${nani.length} 語`,
    `- どうした：${doushita.length} 語`,
    `- **何を × どうした（有効ペア数）**：**${pairCount.toLocaleString('en-US')} 通り**（総当たり ${(nani.length * doushita.length).toLocaleString('en-US')} 通りのうち ${(pairCount / (nani.length * doushita.length) * 100).toFixed(1)}%）`,
    `- **文章全体の組み合わせ**：約 **${(totalCount / 1e8).toFixed(1)} 億通り**（${totalCount.toLocaleString('en-US')} 通り）`,
    '',
    '## 「何を」タグ別内訳',
    '',
    '| タグ | 語数 | 語一覧 |',
    '|---|---:|---|',
    ...tagRows,
    '',
    '## 生成サンプル（30件・「何を」先引き）',
    '',
    ...samples,
    '',
  ];
  fs.writeFileSync(path.join(HERE, 'report.md'), report.join('\n'), 'utf8');
  console.log(
    `生成完了: いつ=${itsu.length}, どこ=${doko.length}, 誰が=${dare.length}, 何を=${nani.length}, どうした=${doushita.length}, ペア=${pairCount}`,
  );
}

main();
