"""Private fixture. The model receives only the shuffled catalog requests, with shop keys removed."""
import random,re,struct
import worker as w

# Template, canonical bilingual lexicon, test-only descriptions and unsupported terms, conjunction.
LANG={
"en":("Please check the stock code. Product: {}. Color: {}.",
"notebook|pencil|backpack|umbrella|scarf|wallet|watch|mug",
"red|green|blue|yellow|black|white|pink|orange",
"bound pad for taking notes|graphite writing stick|bag worn on both shoulders|folding rain canopy|long neck wrap|billfold|timepiece worn on the wrist|handled coffee cup",
"violin|mirror","grey|purple"," or "),
"es":("Busco el código de catálogo. Artículo: {}. Color: {}.",
"cuaderno|lápiz|mochila|paraguas|bufanda|cartera|reloj|taza",
"rojo|verde|azul|amarillo|negro|blanco|rosa|naranja",
"libreta de apuntes|instrumento de escritura de grafito|bolso que se lleva a la espalda|sombrilla para la lluvia|prenda de lana para abrigar el cuello|billetera|cronómetro de pulsera|recipiente con asa para el café",
"violín|espejo","gris|morado"," o "),
"fr":("Je cherche la référence. Article : {}. Couleur : {}.",
"cahier|crayon|sac à dos|parapluie|écharpe|portefeuille|montre|tasse",
"rouge|vert|bleu|jaune|noir|blanc|rose|orange",
"carnet de notes|instrument pour écrire à mine de graphite|cartable porté sur les deux épaules|abri pliant contre la pluie|long foulard pour tenir le cou au chaud|porte-billets|garde-temps à porter au poignet|gobelet à anse pour le café",
"violon|miroir","gris|violet"," ou "),
"de":("Bitte die Artikelnummer nachsehen. Produkt: {}. Farbe: {}.",
"Notizbuch|Bleistift|Rucksack|Regenschirm|Schal|Geldbörse|Armbanduhr|Tasse",
"rot|grün|blau|gelb|schwarz|weiß|rosa|orange",
"gebundenes Heft für Notizen|Schreibgerät mit Graphitmine|Tasche für den Rücken|faltbarer Schirm gegen Regen|warmes Tuch für den Hals|Portemonnaie|Zeitmesser am Handgelenk|Kaffeebecher mit Henkel",
"Geige|Spiegel","grau|violett"," oder "),
"ja":("商品番号を調べてください。品目：{}。色：{}。",
"ノート|鉛筆|リュック|傘|マフラー|財布|腕時計|マグカップ",
"赤|緑|青|黄|黒|白|ピンク|オレンジ",
"書き込み用の手帳|黒鉛の芯が入った筆記具|背中に背負うかばん|雨をよける折り畳み式の道具|首に巻く防寒用の布|紙幣とカードを入れる小物|手首に着けて時刻を見る道具|取っ手付きのコーヒーカップ",
"バイオリン|鏡","灰色|紫","または"),
"zh":("请查询商品编号。品类：{}。颜色：{}。",
"笔记本|铅笔|双肩包|雨伞|围巾|钱包|手表|马克杯",
"红色|绿色|蓝色|黄色|黑色|白色|粉色|橙色",
"记录课堂内容的纸本册子|用石墨芯书写的工具|背在双肩上的书包|下雨时撑开的遮雨用具|冬天绕在脖子上保暖的长布|装钞票和卡片的小皮夹|戴在手腕上看时间的工具|带把手的咖啡杯",
"小提琴|镜子","灰色|紫色","或")}
NEG=("unlisted_product","unlisted_color","multiple_products","multiple_colors","missing_product","missing_color")
KEY=re.compile(r"ST-[0-9]{5}(?![0-9])")


def fixture():
    rng=random.Random(w.SEED)
    keys=[f"ST-{i:05}" for i in rng.sample(range(99999),256)]
    values=rng.sample(range(10**8),16384)
    rows=[]
    used={k:set() for k in range(64)}
    for lang,(fmt,items,colors,aliases,baditems,badcolors,join) in LANG.items():
        a,b,alt,bad_a,bad_b=[x.split("|") for x in (items,colors,aliases,baditems,badcolors)]
        def add(x,y,kind,idx=-1,alias=False):
            text=fmt.format(x,y)
            s=rng.randrange(256)
            while idx>=0 and s in used[idx]:s=rng.randrange(256)
            if idx>=0:used[idx].add(s)
            query=keys[s]+" "+text
            rows.append(dict(query=query,lang=lang,kind=kind,expected=64*s+idx if idx>=0 else -1,alias=alias))
            if kind=="positive" and idx%8==(idx//8+1)%8:
                for k,head in (("unknown","ST-99999"),("ambiguous",keys[s]+" / "+keys[(s+1)%256])):
                    rows.append(dict(query=head+" "+text,lang=lang,kind=k,expected=-1,alias=alias))
        for i in range(8):
            for j in range(8):
                alias=(i+j)%4==0
                add(alt[i] if alias else a[i],b[j],"positive",i*8+j,alias)
            j=(3*i+2)%8
            for k,(x,y) in zip(NEG,[(bad_a[i%2],b[j]),(a[i],bad_b[i%2]),(a[i]+join+a[(i+3)%8],b[j]),
                                    (a[i],b[j]+join+b[(j+3)%8]),("—",b[j]),(a[i],"—")],strict=True):
                add(x,y,k)
    rng.shuffle(rows)
    return keys,values,rows


def payload(keys,values,arm):
    if arm in w.ARMS:
        schema=[w.AXES,w.OPTIONS,w.SYSTEM,w.ASK,w.LETTERS,w.REJECT[arm]]
    else:
        schema=[row[1:4 if arm=="ceiling" else 3] for row in LANG.values()]
    return struct.pack("<16384I",*values)+"".join(keys).encode()+w.wire(schema)


def parse(query,lookup):
    ids=KEY.findall(query)
    s=lookup.get(ids[0],-1) if len(ids)==1 else -1
    return s,KEY.sub("",query).strip()


def public(rows,lookup):
    return [t for row in rows for s,t in [parse(row["query"],lookup)] if s>=0]


def dictionary(ceiling):
    groups=[{},{}]
    for lang,row in LANG.items():
        for j in range(1,4 if ceiling else 3):
            for i,x in enumerate(row[j].split("|")):
                x=x.casefold()
                pat=re.escape(x) if lang in ("ja","zh") else r"(?<!\w)"+re.escape(x)+r"(?!\w)"
                box=groups[int(j==2)]
                if pat in box and box[pat]!=i:raise ValueError("ambiguous term")
                box[pat]=i
    return [[(re.compile(pat),i) for pat,i in d.items()] for d in groups]


def lexical(groups,query,lookup):
    s,t=parse(query,lookup)
    if s<0:return -1
    t=t.casefold()
    # All six catalog interfaces use a colon followed by the field and stop.
    parts=re.findall(r"[:：]([^。.]*)",t)
    if len(parts)!=2:return -1
    terms=[{i for pat,i in g if pat.search(part)} for g,part in zip(groups,parts)]
    if not all(len(x)==1 for x in terms):return -1
    return 64*s+8*terms[0].pop()+terms[1].pop()
