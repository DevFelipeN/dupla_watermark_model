# Marca dupla para rostos 256×256: robusta + semi-frágil (versão 4)

Duas marcas d'água invisíveis de **30 bits** na mesma imagem de rosto (CelebA-HQ, 256×256), lidas sem precisar da imagem original:

| | Marca robusta (versão 3, congelada) | Marca semi-frágil (nova) |
|---|---|---|
| Onde fica | imagem toda | **só no rosto** (elipse suave posicionada pelo detector de rosto) |
| Ataques comuns (JPEG, blur, ruído, resize…) | sobrevive | **sobrevive** |
| Deepfake | sobrevive → diz a **origem** | **quebra** → diz que a imagem foi **alterada** |

A robusta é a da versão 3 ([robust-watermark-model](https://github.com/DevFelipeN/robust-watermark-model)), na versão atual dela: **sem o bloco SE e com pesos fixos na entrada do extrator**. Este projeto acrescenta a semi-frágil, treinada por cima dela.

## Como funciona

**Marcar:**

1. A imagem recebe a robusta v3.
2. O detector de rosto **SCRFD** dá a posição do rosto (5 pontos: olhos, nariz e cantos da boca).
3. A semi-frágil é escrita por cima, com a mesma rede de marcação da v3 (Y → DWT Haar → DCT 8×8 → CNN → máscara mid-band → IDCT → IDWT). A diferença que ela causa é multiplicada por uma **elipse suave do rosto**, **deslocada até o rosto detectado** (o tamanho da elipse é sempre o mesmo). O fundo e o cabelo só têm a robusta.
4. As mensagens vêm de **60 bits** sorteados por imagem: os 30 primeiros vão para a robusta e os 30 últimos para a semi-frágil (independentes).

**Verificar** (`avaliar_marca_dupla.py`). Quem verifica tem os 60 bits (as duas chaves):

1. lê a robusta e compara com os 30 primeiros bits → **origem** (Bit Accuracy);
2. lê a semi-frágil e mede a **concordância** com os 30 últimos bits (fração de bits iguais);
3. concordância abaixo do limiar (padrão **0,75**) → imagem **alterada**.

Como cada marca é comparada com os próprios bits, um bit errado da robusta não conta contra a semi-frágil. Na versão anterior, a semi-frágil esperada era a robusta lida XOR uma chave, e os erros das duas marcas se somavam (veja [60 bits × robusta XOR chave](#60-bits--robusta-xor-chave)). O protocolo antigo continua disponível com `--esquema_xor`.

Como a semi-frágil tem 30 bits, a concordância anda em passos de 1/30: o limiar 0,75 quer dizer que a imagem só é aceita como **não alterada** se **pelo menos 23 dos 30 bits** baterem. Se a semi-frágil foi destruída (bits no acaso), a chance de 23 ou mais baterem por sorte é de **0,26%** (binomial), ou seja, um deepfake que apaga a marca é detectado em pelo menos 99,7% das vezes. A escolha do limiar está em [Escolha do limiar](#escolha-do-limiar).

A leitura das duas marcas é feita na imagem inteira, sem detector: o SCRFD só decide onde a semi-frágil é escrita.

Cada marca tem o seu extrator (mesma arquitetura U-Net da v3, pesos diferentes). Os dois recebem as sub-bandas LL, LH e HL multiplicadas por **alpha × peso da sub-banda** (5 × 0,30 / 0,35 / 0,35 = 1,50 / 1,75 / 1,75), a mesma ponderação usada na marcação, fixa e salva no checkpoint (buffer `escala_entrada`).

![Arquitetura da marca dupla](my_tests/arquitetura/arquitetura_marca_dupla.png)

Figura gerada por `gerar_figura_marca_dupla.py` (PNG e PDF em `my_tests/arquitetura/`).

### Treino da semi-frágil (`train_fragil.py`)

A robusta fica congelada. A semi-frágil começa dos pesos da robusta v3 e, a cada batch:

1. a imagem recebe a robusta e depois a semi-frágil (alpha fixo, 5), na elipse posicionada pelo rosto;
2. **ataque comum** (`--benign_attack_set benigno_forte`: nenhum, JPEG simulado e real com qualidade 30–95, blur, median 3, ruído leve, resize 0,3–0,9, resize + JPEG, dropout de 3–20% dos pixels e salt & pepper de 1–5%) → o extrator da semi-frágil deve **ler** a mensagem (BCE);
3. **manipulação do rosto** (`marca_fragil.MANIPULACOES`, sorteada, sempre no rosto da imagem) → o extrator deve **não ler**: o alvo da BCE é 0,5 em todos os bits, ou seja, bits no acaso. Em metade das vezes um ataque comum vem depois, porque deepfakes reais também saem recomprimidos:
   - `troca_rosto`: cola o rosto de outra imagem (sem marca), com a cor ajustada e a borda suave;
   - `regenera_rosto`: o rosto perde os detalhes finos e ganha ruído novo, como a saída de um gerador;
   - `deforma_rosto`: campo de deformação suave no rosto, como uma reencenação;
   - `mistura_rosto`: mistura parcial de dois rostos;
   - `troca_miolo` (sutil): troca só olhos, nariz e boca, com borda bem suave;
   - `troca_detalhes` (sutil): mantém cor e forma do rosto e troca só a textura fina (onde a marca fica);
   - `edita_regiao` (sutil): troca uma região pequena (olhos, boca ou nariz);
4. **imagem só com a robusta** → o extrator da semi-frágil também deve não ler, para não aprender a "ler" a robusta, que sobrevive aos deepfakes;
5. **a robusta continua legível** com a semi-frágil por cima (BCE do extrator robusto congelado);
6. **qualidade**: MSE + 0,005 × LPIPS entre a imagem com as duas marcas e a só com a robusta. Só entra depois que a semi-frágil lê 85% nos ataques comuns e cresce até o peso máximo em 3.000 passos.

**Nenhum dos 7 deepfakes reais entra no treino.** Todos ficam para a avaliação, o que mostra se a detecção generaliza.

No fim de cada época, uma validação rápida (200 imagens do `val`) mostra a acurácia da semi-frágil e da robusta sem ataque, com JPEG 50, resize 0,5, blur e após cada manipulação, além do PSNR, e salva a melhor época em `<nome>_melhor.pth`. A validação mede as imagens como são e também com o rosto deslocado até ±40 px (chaves `deslocado | …`), e a nota da melhor época usa os dois.

### Elipse posicionada pelo rosto

1. `preparar_pontos_scrfd.py` detecta o rosto de cada imagem com o SCRFD-10G e salva os 5 pontos em `pontos_scrfd/train.npz` e `pontos_scrfd/val.npz` (incluídos no repositório). O **molde** é a posição média desses pontos no CelebA-HQ (onde a elipse foi desenhada).
2. `pontos_rosto.mascara_por_pontos` leva a elipse até o rosto de cada imagem. As regiões das manipulações (miolo, olhos, boca) acompanham o rosto do mesmo jeito.

Três modos (`--elipse`):

| Modo | O que faz |
|---|---|
| `posicao` (**modelo atual**) | a elipse é **só deslocada** até o centro do rosto, com o tamanho e a inclinação fixos |
| `scrfd` | a elipse acompanha posição, **escala e rotação** do rosto |
| `fixa` | a elipse fica sempre no centro da imagem (modelo anterior, sem detector) |

O modelo atual usa `posicao` porque as imagens são 256×256 com rostos de tamanho parecido: o que muda de uma foto para outra é a posição do rosto, não o tamanho. **No treino as imagens não são deslocadas** (`--aug_geometrica 0`): a elipse segue o rosto de cada imagem do CelebA-HQ como ele é.

### O que mudou em relação à versão anterior

| | Versão anterior | Versão atual |
|---|---|---|
| Robusta | v3 com bloco SE no extrator | v3 **sem SE**, com **pesos fixos** na entrada do extrator |
| Extrator da semi-frágil | com SE | **sem SE**, com os mesmos pesos fixos |
| Elipse da semi-frágil | fixa no centro da imagem | **deslocada até o rosto** detectado pelo SCRFD |
| Ataques do treino da semi-frágil | só edições leves (`benigno_realista`) | edições leves **e fortes** (`benigno_forte`) |
| Limiar | 0,8 | **0,75** (23 de 30 bits) |
| Mensagens e verificação | semi-frágil = robusta XOR chave; esperada = robusta **lida** XOR chave | **60 bits** (30 + 30 independentes); cada marca comparada com os **próprios** bits |

- **Por que tirar o SE:** com 3 canais, a camada do meio do SE tem um único neurônio, que nos modelos treinados ficou sempre negativo (zerado pelo ReLU). O SE virou 3 pesos fixos, iguais para qualquer imagem. No lugar dele, o extrator recebe a mesma ponderação da marcação (alpha × peso da sub-banda). Na robusta, isso subiu a marca exata média de 84,7% para 88,0% (veja o README da versão 3).
- **Por que o detector de rosto:** com a elipse fixa, o método supõe que o rosto está no centro da imagem. Com a elipse posicionada pelo SCRFD, a semi-frágil é escrita onde o rosto realmente está.
- **Por que os ataques fortes no treino:** antes, a semi-frágil só via edições leves (JPEG ≥ 50, resize ≥ 0,5, sem dropout nem salt & pepper) e dava alarme falso em boa parte das imagens com dropout (40–88%) e salt & pepper 5% (44%). Treinada também com eles, ela passou a aguentá-los **sem deixar de quebrar nos deepfakes**.
- **Resultado** (mesmo limiar 0,75 e mesmo protocolo XOR nos dois, comparado com a semi-frágil por posição treinada só com edições leves): alarme falso médio nos 16 ataques de **15,9% → 4,0%**, detecção média dos 7 deepfakes de 47,8% → 47,4% (SimSwap, InSwapper e LivePortrait continuam em 96,5–99,5%) e AUC (separação ataque comum × deepfake) de **0,68 → 0,74**. O PSNR não mudou (46,1 dB).
- **Por que 60 bits:** com a semi-frágil esperada calculada a partir da robusta lida, cada bit errado da robusta virava um bit "errado" da semi-frágil. No JPEG 30, a robusta erra 2 bits ou mais em 39% das imagens, e quase metade dos alarmes falsos vinha daí. Com cada marca comparada com os próprios bits, o alarme falso médio caiu de **4,0% para 2,9%** (CelebA-HQ) e de 6,7% para 5,4% (LFW), sem perder detecção.

## Modelo atual

| Item | Valor |
|---|---|
| Robusta | `output/checkpoints/robusta.pth` (12 MB, o mesmo `v3_extrator_pesos_final.pth` da versão 3: sem SE, com pesos fixos no extrator) |
| Semi-frágil | `output/checkpoints/semifragil.pth` (12 MB, a última época do treino, a 20, que também foi a de melhor nota) |
| Elipse | `posicao` (deslocada até o rosto pelo SCRFD, tamanho fixo) |
| Ataques do treino | `benigno_forte` (leves + JPEG 30, resize 0,3, dropout até 20% e salt & pepper até 5%) |
| Limiar | 0,75 (pelo menos 23 dos 30 bits da semi-frágil iguais aos inseridos) |
| Resolução / marcas | 256×256 / 60 bits por imagem: 30 da robusta + 30 da semi-frágil |
| Alpha | 5 nas duas (salvo em cada checkpoint) |
| Treino da semi-frágil | 20 épocas a partir dos pesos da robusta, batch 16, LR em cosseno 5e-5 → 1e-6, sem deslocar as imagens (≈2h20 numa RTX 3090) |
| Dataset | CelebA-HQ 256×256: 28.000 imagens de treino e 2.000 de validação |

> Os dois checkpoints estão incluídos no repositório e são os padrões de todos os scripts. Eles só carregam com o `watermark_embedding.py` e o `watermark_extraction.py` daqui (a máscara DCT é o buffer `dct_band_mask`; a escala do extrator, o buffer `escala_entrada`). Os checkpoints antigos (com SE e elipse fixa) saíram da pasta, mas continuam no histórico do git e também carregam com este código.

## Instalação

### 1. Ambiente

```bash
conda env create -f environment.yml
conda activate watermark-v3
```

O mesmo ambiente da versão 3 (Python 3.12, PyTorch 2.11 com CUDA 12.8, `pytorch_wavelets`, `torch-dct`, `kornia`, `lpips`, `DISTS-pytorch`, `torchmetrics`, …). Para outra versão de CUDA, troque o índice do PyTorch no arquivo. Na primeira execução, o LPIPS e o DISTS baixam os próprios pesos.

### 2. Dataset

CelebA-HQ em 256×256, separado por gênero na validação (a avaliação usa metade de cada gênero):

```text
Dataset/
└── celeba_hq/
    ├── train/
    │   ├── female/   (imagens .jpg)
    │   └── male/
    └── val/
        ├── female/
        └── male/
```

Crie a pasta `Dataset/` na raiz do projeto (ela não está no repositório: a licença do CelebA-HQ não permite redistribuir as imagens). Uma fonte é o Kaggle (`kaggle datasets download -d lamsimon/celebahq`), que já vem em `train/` e `val/` com `female/` e `male/`. As imagens são redimensionadas para 256×256 pelos scripts. `Dataset/` também pode ser um link simbólico para um dataset que já esteja em outro lugar (`ln -s /caminho/do/dataset Dataset`).

### 3. Modelos treinados e pontos do rosto

Já vêm no repositório: os checkpoints em `output/checkpoints/` (veja [Modelo atual](#modelo-atual)) e os pontos do SCRFD das imagens do CelebA-HQ em `pontos_scrfd/`. Para treinar a semi-frágil de novo, veja [Treino](#treino).

## Uso

Todos os comandos rodam de dentro desta pasta, com o ambiente ativado.

### Avaliar a marca dupla (métricas principais)

```bash
python avaliar_marca_dupla.py --num_images 2000 --sem_deepfakes --output results/marca_dupla_2000
```

- Marca as imagens de validação com as duas marcas (a semi-frágil na elipse posicionada pelos pontos de `pontos_scrfd/val.npz`), aplica os **16 ataques** do `evaluate.py` da versão 3 e lê as duas marcas de cada imagem atacada.
- `--num_images N`: usa N imagens (metade de cada gênero; padrão 200).
- `--limiar`: concordância abaixo da qual a imagem é considerada alterada (padrão 0,75, ou seja, pelo menos 23 de 30 bits).
- `--fragil`, `--robusta`: outros checkpoints (padrão: os do modelo atual).
- `--esquema_xor`: protocolo antigo (semi-frágil esperada = robusta lida XOR chave), só para reproduzir os resultados anteriores. O padrão são 60 bits, cada marca comparada com os próprios bits.
- `--celeba_val_dir`, `--pontos`: outra pasta de imagens e os pontos do rosto dela. Uma pasta sem as subpastas `female/` e `male/` (como o LFW) usa as N primeiras imagens em ordem alfabética.
- Use um `--output` diferente a cada execução: a pasta é sobrescrita.

Saídas em `--output`:

- `media_per_attack.csv`: a mesma tabela do `evaluate.py` (robusta: BER, Bit Accuracy, Accuracy; PSNR, SSIM, LPIPS e DISTS entre a original e a atacada) e mais três colunas da semi-frágil:
  - `Semi-frágil Acc (%)`: fração de bits certos da semi-frágil;
  - `Concordância (%)`: semi-frágil lida × esperada. Com 60 bits é igual à `Semi-frágil Acc`; com `--esquema_xor`, a esperada é a robusta lida XOR chave;
  - `Alterada (%)`: imagens com concordância abaixo do limiar (falso positivo nos ataques comuns, detecção nos deepfakes).

  A última linha (`sem_semifragil`) é um controle: a imagem só com a robusta, em que a semi-frágil deve dar ≈50%.
- `results_per_image.csv`: uma linha por imagem e ataque.
- `qualidade.csv` e `qualidade_por_imagem.csv`: original × dupla e original × só robusta.
- `exemplo.png`: original | só robusta | dupla | diferença da semi-frágil ×20.

O terminal mostra também a taxa de falsos positivos nos ataques comuns, a taxa de detecção nos deepfakes, a origem recuperada nos deepfakes e a AUC.

### Avaliar com deepfakes (opcional)

```bash
python avaliar_marca_dupla.py --num_images 200 --output results/marca_dupla_deepfakes_200
```

Sem `--sem_deepfakes`, roda também os 7 deepfakes: DiffAE (atributo `Young`), BlendFace, SimSwap, InSwapper, StarGAN (`Male`), HiSD (óculos) e LivePortrait (`--deepfakes inswapper,simswap` escolhe quais). Cada imagem recebe uma identidade de origem fixa do mesmo gênero (`pares_origem.csv`). Exige os modelos de deepfake e um ambiente conda para cada um, que **não estão neste repositório**. Os caminhos ficam no início de `deepfake_attack.py` e podem ser trocados pelas variáveis de ambiente `DEEPFAKE_ROOT` (pasta com os modelos: `BlendFace/`, `SimSwap/`, `inswapper/`, `stargan/`, `HiSD/`, `LivePortrait/`, `diffae256/` e `origens_faceswap/`) e `CONDA_ENVS` (pasta dos ambientes conda, um por modelo: `blendeface`, `simswap`, `inswapper`, `stargan`, `liveportrait`, `diffae`). O DiffAE leva ≈11 s por imagem.

### Testar com o rosto fora do centro

```bash
python comparar_deslocado.py --num_images 500 --output results/comparar_deslocado
python comparar_deslocado.py --num_images 500 --fixa <semi-frágil com elipse fixa>.pth --output results/comparar_deslocado_fixa
```

As mesmas imagens de validação passam por quatro cenários **antes** de serem marcadas, como se fossem outras fotos: `original`, `deslocado` (rosto até ±40 px fora do lugar), `rosto 75%` e `rosto 50%` (imagem reduzida, girada até ±15° e deslocada). Em cada cenário, mede o alarme falso em 5 ataques comuns e a detecção nas 7 manipulações do treino, feitas no rosto verdadeiro. Sem argumentos, avalia só o modelo atual; `--fixa` e `--scrfd` acrescentam modelos para comparar. Saída: `resultados.csv` e a tabela de % de imagens acusadas de alteradas no terminal.

### Análise de Fourier e ataque espectral

```bash
python analise_fourier.py --num_images 500 --output results/analise_fourier
```

- **Espectro das marcas:** FFT 2D do resíduo de cada marca na luminância (robusta, semi-frágil e as duas juntas), com a média de todas as imagens. Gera `espectro_medio.png`, `perfil_radial.png` (potência por frequência) e `sobrevivencia.png` (quanto da semi-frágil sobra depois de JPEG, resize e blur, por frequência), e mede se há picos (`resumo_espectro.csv`).
- **Ataque espectral:** o atacante estima, na primeira metade das imagens, as frequências com maior razão marca/imagem e zera de 1% a 90% delas na segunda metade. Mede as duas marcas e o PSNR da imagem atacada (`ataque_espectral.csv`).
- Leva poucos minutos com 500 imagens.

### Marcar uma imagem e ver a diferença

```bash
python collect_image_by_diff.py --models_path output/checkpoints/robusta.pth \
    --fragil output/checkpoints/semifragil.pth \
    --dataset_dir Dataset/celeba_hq/val --output_dir my_tests/exemplo \
    --reference_name 003251 --reference_file 003251.jpg --image_resolution 256

# diferença da semi-frágil (só robusta × dupla)
python watermark_diff.py --original my_tests/exemplo/003251_so_robusta.png \
    --watermarked my_tests/exemplo/003251_marcada.png --output_dir my_tests/exemplo/diff_semifragil

# diferença das duas marcas (original × dupla)
python watermark_diff.py --original my_tests/exemplo/003251_original.png \
    --watermarked my_tests/exemplo/003251_marcada.png --output_dir my_tests/exemplo/diff_dupla
```

O primeiro salva a original, a imagem só com a robusta e a imagem com as duas marcas; o `watermark_diff.py` gera a diferença amplificada (`diferenca.png`), um grid comparativo e imprime o PSNR. Troque `--reference_file` para usar outra imagem do dataset.

> O `collect_image_by_diff.py` escreve a semi-frágil na elipse **fixa** do centro, sem os pontos do SCRFD. Para as imagens do CelebA-HQ, com o rosto centralizado, o resultado é quase o mesmo; a avaliação usa sempre a elipse posicionada pelo rosto.

### Treino

Os pontos do SCRFD já estão em `pontos_scrfd/`. Para gerá-los de novo (≈10 min; ambiente `detectores`, com onnxruntime e insightface, e o modelo `scrfd_10g.onnx` em `../../detetores_rostos/modelos/` ou passado em `--modelo`):

```bash
~/miniconda3/envs/detectores/bin/python preparar_pontos_scrfd.py
```

Treino do modelo atual (ambiente `watermark-v3`):

```bash
python train_fragil.py --dataset_path Dataset/celeba_hq/train \
    --output output_fragil/fragil_posicao_ataques_fortes --num_epochs 20 \
    --elipse posicao --aug_geometrica 0 --benign_attack_set benigno_forte
```

Opções principais:

| Opção | Padrão | O que faz |
|---|---|---|
| `--robust_checkpoint` | `output/checkpoints/robusta.pth` | marca robusta (congelada) |
| `--alpha` | 5 | força da semi-frágil (fixa) |
| `--elipse` | `scrfd` | `posicao` = elipse deslocada até o rosto (modelo atual); `scrfd` = acompanha também escala e rotação; `fixa` = no centro |
| `--aug_geometrica` | 0,7 | fração das imagens reduzidas, giradas e deslocadas a cada lote (**0 no modelo atual**) |
| `--aug_escala`, `--aug_rotacao`, `--aug_deslocamento` | dependem de `--elipse` | faixa de escala, rotação máxima (graus) e deslocamento extra (px) do aumento |
| `--pontos`, `--val_pontos` | `pontos_scrfd/train.npz`, `pontos_scrfd/val.npz` | pontos do SCRFD |
| `--mask_floor` | 0 | fração da semi-frágil fora do rosto (0 = só no rosto) |
| `--fragility_weight` | 1,0 | peso de "não ler" nas manipulações |
| `--no_mark_weight` | 0,5 | peso de "não ler" sem a marca semi-frágil |
| `--robust_weight` | 1,0 | peso que mantém a robusta legível |
| `--benign_attack_set` | `benigno_realista` | ataques que a semi-frágil deve aguentar: `benigno_forte` = leves + JPEG 30–95, resize 0,3–0,9, dropout 3–20% e salt & pepper 1–5% (**modelo atual**); `benigno_realista` = só os leves (JPEG 50–95, resize 0,5–0,9, blur, median 3, ruído leve); `v3` = os mesmos da robusta |
| `--manipulacoes` | as 7 | manipulações de treino, separadas por vírgula |
| `--init_from` | `robusta` | `zero` = começa com pesos aleatórios |
| `--resume` | — | continua o treino de um checkpoint da semi-frágil |
| `--limit` | 0 | usa só N imagens (teste rápido) |

- O treino salva em `<output>/checkpoints/` o `*_melhor.pth` (melhor época, o usado no modelo atual) e o `*_final.pth`, e os logs do TensorBoard em `<output>/logs/` (`tensorboard --logdir <output>/logs`). Checkpoints e logs não vão para o repositório (`.gitignore`), exceto os dois de `output/checkpoints/`.
- A validação do fim de cada época mede só JPEG 50, resize 0,5 e blur entre os ataques comuns: ela não vê os ataques fortes, então confira o `*_final.pth` na avaliação completa. No modelo atual, a nota sobe até ≈38 na época 8 e chega a 40,2 na época 20 (a melhor).
- Use um `--output` diferente para cada treino.

## Resultados do modelo atual

`avaliar_marca_dupla.py` com 60 bits (cada marca comparada com os próprios bits), alpha 5 nas duas marcas, limiar 0,75, seed 42. Pastas: `results/marca_dupla_60bits_2000`, `results/marca_dupla_60bits_deepfakes_200` e `results/lfw_2000_marca_dupla_60bits`.

### Qualidade (2.000 imagens de validação)

| | PSNR | SSIM | LPIPS | DISTS |
|---|---|---|---|---|
| Original × só robusta | 47,72 dB | 0,992 | 0,0034 | 0,029 |
| Original × robusta + semi-frágil | 46,09 dB | 0,988 | 0,0058 | 0,035 |

A semi-frágil custa ≈1,6 dB de PSNR, concentrados no rosto. A linha "só robusta" vem da avaliação da versão 3 (mesmas 2.000 imagens).

### Ataques comuns (2.000 imagens)

"Robusta" é a Bit Accuracy da marca de origem (lida × 30 primeiros bits); "Concordância" é a semi-frágil lida × os 30 últimos bits, que é o que a verificação usa; "Alterada" é a fração de imagens que a verificação marcaria como alteradas (aqui, **falso positivo**).

| Ataque | Parâmetro | Robusta | Concordância | Alterada |
|---|---|---|---|---|
| Nenhum | – | 100% | 99,91% | 0% |
| JPEG | Q=75 | 99,97% | 98,41% | 0% |
| JPEG | Q=50 | 99,54% | 94,02% | 0,45% |
| JPEG | Q=30 | 95,50% | 82,55% | 16,0% |
| Blur | σ=2 | 99,87% | 97,27% | 0,20% |
| Median | 3×3 | 99,88% | 96,92% | 0,20% |
| Median | 5×5 | 99,46% | 87,94% | 6,4% |
| Ruído | σ=0,02 | 100% | 99,77% | 0% |
| Ruído | σ=0,05 | 99,79% | 95,26% | 0% |
| Salt & pepper | 1% | 99,99% | 99,61% | 0% |
| Salt & pepper | 5% | 99,46% | 94,82% | 0,10% |
| Dropout | 5% | 99,92% | 97,76% | 0% |
| Dropout | 10% | 99,63% | 94,42% | 0,25% |
| Dropout | 20% | 98,28% | 86,35% | 6,0% |
| Resize | 0,5 | 99,69% | 92,54% | 1,7% |
| Resize | 0,3 | 98,17% | 83,29% | 15,7% |
| Controle: só a robusta | – | 100% | 50,32% | 99,6% |

- A robusta continua acima de 95% de Bit Accuracy em todos os ataques, com a semi-frágil por cima.
- Em 12 dos 16 ataques, inclusive salt & pepper 5% e dropout até 10%, a semi-frágil quase nunca acusa alteração (≤1,7%). Média do alarme falso nos 16 ataques: **2,9%**.
- Sobram quatro ataques fortes: JPEG 30 (16,0%), resize 0,3 (15,7%), median 5×5 (6,4%) e dropout 20% (6,0%). Eles apagam boa parte dos detalhes finos do rosto, onde a semi-frágil fica (veja [Limitações](#limitações)).
- No controle, sem a semi-frágil, a concordância fica em ≈50% (acaso) e a imagem é acusada como alterada: o extrator da semi-frágil não lê a robusta.

### Deepfakes (200 imagens, 100 femininas e 100 masculinas)

"Alterada" aqui é a **taxa de detecção**.

| Deepfake | Robusta (origem) | Concordância | Alterada |
|---|---|---|---|
| SimSwap | 99,85% | 48,40% | 99,5% |
| InSwapper | 99,72% | 51,45% | 99,0% |
| LivePortrait | 84,98% | 51,88% | 97,0% |
| DiffAE (Young) | 99,97% | 87,43% | 23,0% |
| BlendFace | 100% | 89,97% | 14,5% |
| HiSD (óculos) | 99,25% | 91,47% | 1,0% |
| StarGAN (Male) | 99,68% | 94,95% | 0% |

- **Troca de rosto completa** (SimSwap, InSwapper) e **reencenação** (LivePortrait) são detectadas em quase todas as imagens (**98,5%** em média), e a robusta continua dizendo a origem.
- **DiffAE** e **BlendFace** são detectados em parte.
- **Edições de atributo** (HiSD, StarGAN) preservam a maior parte da textura do rosto e não quebram a semi-frágil.
- Média de detecção dos 7: 47,7%. AUC (concordância, deepfake × ataque comum): 0,75 com os 7 e **0,996** só com os três detectáveis.

### LFW (2.000 imagens)

As 2.000 primeiras imagens do LFW-funneled em ordem alfabética (`datasets_avaliacao/lfw_2000`, 250×250, redimensionadas para 256×256), com os pontos do rosto em `pontos_scrfd/lfw_2000.npz` (SCRFD achou rosto nas 2.000). Fotos de outra fonte, já comprimidas em JPEG e com rosto e fundo diferentes do CelebA-HQ, sem nenhum treino nelas.

```bash
python avaliar_marca_dupla.py --celeba_val_dir ../../datasets_avaliacao/lfw_2000 --pontos pontos_scrfd/lfw_2000.npz \
    --num_images 2000 --sem_deepfakes --output results/lfw_2000_marca_dupla_60bits
```

| | PSNR | SSIM | LPIPS | DISTS |
|---|---|---|---|---|
| Original × robusta + semi-frágil | 46,17 dB | 0,986 | 0,0111 | 0,047 |

| Ataque | Parâmetro | Robusta | Concordância | Alterada |
|---|---|---|---|---|
| Nenhum | – | 100% | 99,41% | 0,95% |
| JPEG | Q=75 | 99,98% | 97,38% | 1,1% |
| JPEG | Q=50 | 99,34% | 91,45% | 1,9% |
| JPEG | Q=30 | 94,08% | 78,60% | 31,7% |
| Blur | σ=2 | 99,89% | 95,88% | 1,3% |
| Median | 3×3 | 99,94% | 96,59% | 1,2% |
| Median | 5×5 | 99,57% | 86,94% | 8,5% |
| Ruído | σ=0,02 | 100% | 99,33% | 0,70% |
| Ruído | σ=0,05 | 99,82% | 94,59% | 1,2% |
| Salt & pepper | 1% | 100% | 99,20% | 0,50% |
| Salt & pepper | 5% | 99,39% | 94,25% | 1,2% |
| Dropout | 5% | 99,96% | 98,06% | 0,60% |
| Dropout | 10% | 99,79% | 95,30% | 1,1% |
| Dropout | 20% | 98,95% | 87,53% | 5,9% |
| Resize | 0,5 | 99,67% | 89,04% | 5,9% |
| Resize | 0,3 | 98,83% | 81,43% | 22,1% |
| Controle: só a robusta | – | 100% | 49,55% | 100% |

- A robusta se mantém (≥94% em todos os ataques). Alarme falso médio da semi-frágil: **5,4%** (2,9% no CelebA-HQ).
- O JPEG 30 pesa mais (31,7%): as fotos do LFW já vêm comprimidas, e a segunda compressão forte apaga mais a semi-frágil.

### Escolha do limiar

Gráficos de `analise_limiar.py` (PNG e PDF em `my_tests/analise_limiar/`). Detecção só dos três deepfakes que a marca detecta (SimSwap, InSwapper, LivePortrait); alarme falso = média dos 16 ataques comuns.

| Limiar | Bits exigidos | Alarme falso CelebA-HQ / LFW | 3 deepfakes detectados | Marca destruída aceita por acaso |
|---|---|---|---|---|
| 0,70 | 21 de 30 | 0,7% / 2,1% | 95,0% (LivePortrait 89,0%) | 2,1% |
| **0,75** | 23 de 30 | 2,9% / 5,4% | **98,5%** | 0,26% |
| 0,80 | 24 de 30 | 5,1% / 8,0% | 98,8% | 0,07% |

0,75 é o equilíbrio: de 0,70 para 0,75 a detecção sobe 3,5 pontos (o LivePortrait de 89% para 97%) e a chance do acaso cai de 2,1% para 0,26%; de 0,75 para 0,80 a detecção quase não muda e o alarme falso sobe ≈2,5 pontos nas duas bases.

![Limiar × detecção e alarme falso](my_tests/analise_limiar/1_limiar_taxas.png)

![Distribuição da concordância](my_tests/analise_limiar/2_distribuicao.png)

Os falsos positivos vêm quase todos de quatro ataques (JPEG 30, resize 0,3, median 5×5 e dropout 20%), que crescem rápido com o limiar (`my_tests/analise_limiar/4_mapa_ataques.png`). A curva ROC (`3_roc.png`) dá AUC 0,996 para a dupla e 0,981 para a semi-frágil sozinha.

### 60 bits × robusta XOR chave

Mesmo modelo, mesmas imagens; muda só como a semi-frágil esperada é obtida. Limiar 0,75.

| | Robusta XOR chave (antigo) | 60 bits (atual) |
|---|---|---|
| Alarme falso, CelebA-HQ / LFW | 4,0% / 6,7% | **2,9% / 5,4%** |
| JPEG 30, CelebA-HQ / LFW | 25,8% / 46,7% | **16,0% / 31,7%** |
| Dropout 20% (CelebA-HQ) | 10,6% | 6,0% |
| Três deepfakes detectáveis | 98,2% | 98,5% |
| PSNR | 46,1 dB | 46,1 dB |

No esquema antigo, um bit errado da robusta trocava o bit esperado da semi-frágil, e os erros das duas marcas se somavam. O ganho aparece nos ataques em que a robusta também erra (JPEG 30, dropout 20%, resize 0,3).

### Rosto fora do centro (`comparar_deslocado.py`, 500 imagens)

% de imagens acusadas de alteradas, limiar 0,75, ainda com o protocolo antigo (robusta XOR chave; o `comparar_deslocado.py` não foi atualizado para 60 bits). Nos ataques comuns, quanto **menor**, melhor (alarme falso); nas manipulações de treino, quanto **maior**, melhor (detecção). "Deslocado" = o rosto até ±40 px fora do lugar, com o mesmo tamanho.

| | Original | Deslocado ±40 px |
|---|---|---|
| Sem ataque | 0,2 | 0 |
| JPEG 75 | 0 | 0 |
| JPEG 50 | 0,8 | 2,0 |
| Blur | 0,4 | 0,6 |
| Resize 0,5 | 2,4 | 5,4 |
| troca_rosto | 99,6 | 99,6 |
| regenera_rosto | 100 | 99,0 |
| deforma_rosto | 99,4 | 99,4 |
| mistura_rosto | 98,0 | 93,2 |
| troca_miolo | 98,8 | 98,4 |
| troca_detalhes | 99,4 | 97,8 |
| edita_regiao | 17,6 | 19,2 |

- Com a elipse posicionada pelo rosto, a semi-frágil detecta as manipulações e quase não dá alarme falso tanto com o rosto no lugar quanto deslocado.
- `edita_regiao` (troca só de olhos, boca ou nariz) é a manipulação menos detectada: 17,6%. Com o treino só com edições leves eram ≈30%; treinar com os ataques fortes deixou a marca um pouco mais resistente a alterações pequenas.
- O script também testa rostos reduzidos a 75% e 50% (fora do escopo, porque a elipse não muda de tamanho): com 75% os resultados são parecidos com os do rosto no lugar; com 50%, o alarme falso sobe (até 31% no resize 0,5) e a detecção cai.

### Análise de Fourier (`analise_fourier.py`, 500 imagens)

![Espectro médio da imagem e dos resíduos das marcas](my_tests/analise_fourier/espectro_medio.png)

![Potência por frequência](my_tests/analise_fourier/perfil_radial.png)

| | Pico / mediana | Energia no 1% de frequências mais fortes | Frequência mediana da energia |
|---|---|---|---|
| Imagem original | 1.216.065 | 93,7% | 0,008 ciclo/px |
| Resíduo da robusta | 30 | 9,8% | 0,35 ciclo/px |
| Resíduo da semi-frágil | 25 | 9,3% | 0,35 ciclo/px |

- **Sem picos:** a energia das marcas é espalhada (as 1% de frequências mais fortes têm só ≈10% da energia, contra 94% numa imagem natural). Não há o padrão em grade da v1, e a marca não pode ser apagada filtrando algumas frequências isoladas.
- **Faixa:** as duas marcas ficam mais fortes entre 0,1 e 0,17 ciclo/px, com um patamar de 0,35 a 0,55, com leve orientação diagonal. Em todas as frequências ficam 100 a 1000 vezes abaixo da potência da própria imagem (por isso são invisíveis). A robusta e a semi-frágil ocupam as mesmas frequências; a semi-frágil tem 3 a 4 vezes menos potência.

![Quanto da semi-frágil sobrevive a cada ataque](my_tests/analise_fourier/sobrevivencia.png)

- **Por que JPEG 30 e resize 0,3 ainda quebram a semi-frágil:** resize e blur apagam 85–90% da potência dela a partir de 0,15 ciclo/px, justamente a faixa onde ela fica; o JPEG apaga sobretudo a faixa de 0,5–0,6 ciclo/px, mais forte quanto menor a qualidade. (Nas faixas em que a curva do JPEG passa de 1, o que aparece é o ruído de quantização do próprio JPEG, não a marca.)

**Ataque espectral.** Atacante forte: ele tem pares original/marcada para estimar as frequências da marca (250 imagens) e ataca outras 250, zerando as frequências com maior razão marca/imagem em R, G e B.

| Frequências removidas | Robusta: bits certos | Robusta: marca exata | Semi-frágil: alterada | PSNR atacada × dupla |
|---|---|---|---|---|
| 0–20% | 100% | 100% | 0% | ≥ 46,6 dB |
| 40% | 100% | 100% | 0,4% | 42,4 dB |
| 60% | 98,0% | 59,2% | 11,6% | 36,4 dB |
| 80% | 76,6% | 0% | 96,4% | 31,8 dB |
| 90% | 61,5% | 0% | 99,6% | 29,6 dB |

- Até 40% das frequências removidas, nenhuma das duas marcas é afetada. A robusta só some com 80% removido, com a imagem em ≈32 dB (estrago parecido com o de um JPEG 30).
- Com estrago parecido, esse ataque é mais eficaz contra a robusta que os ataques comuns: JPEG 30 (32,9 dB) ainda deixa 95,5% dos bits certos e resize 0,3 (30,0 dB), 98,3%; o ataque espectral com 80% removido deixa 76,6%.
- A semi-frágil apagada faz a imagem ser acusada de **alterada**: o ataque não serve para falsificar uma imagem como autêntica.

### Aparência das marcas

![Original, duas marcas e diferenças](my_tests/marca_dupla_alpha5_003251/comparacao_marca_dupla.png)

*Imagem 003251: original, com as duas marcas, e as diferenças da robusta (×15), da semi-frágil (×30, concentrada no rosto) e total (×15); embaixo, recorte ampliado. Figura feita com o modelo anterior (com SE e elipse fixa); a marcação do modelo atual usa a mesma arquitetura e a mesma máscara.*

### Limitações

- **Fronteira benigno × malicioso:** mesmo treinada com eles, JPEG 30 (16,0% de alarme falso; 31,7% no LFW), resize 0,3 (15,7%) e dropout 20% (6,0%) ainda derrubam a semi-frágil em parte das imagens. São os ataques que mais apagam os detalhes finos do rosto, o mesmo que as manipulações fazem.
- **Edição de atributos** (HiSD, StarGAN) é pouco detectada, e DiffAE, BlendFace e `edita_regiao` só em parte.
- **Pontos do rosto calculados antes:** a avaliação e o treino usam os pontos do SCRFD salvos em `pontos_scrfd/`. Uma imagem sem pontos salvos recebe a posição média (a mesma da elipse fixa). Em uso real, o detector precisa rodar na hora, em cada imagem nova.
- **Tamanho do rosto:** a elipse só é deslocada, não muda de tamanho. Rostos muito menores ou maiores que os do CelebA-HQ ficam fora do escopo.
- **LivePortrait** continua sendo o caso mais difícil para a robusta (85% de Bit Accuracy).
- **Remoção espectral:** a marca ocupa uma faixa de frequências fixa (0,1–0,55 ciclo/px, diagonal) que pode ser estimada. Um atacante com pares original/marcada remove a robusta degradando a imagem a ≈32 dB, menos do que precisaria com JPEG ou resize.

## Arquivos principais

| Arquivo | Função |
|---|---|
| `marca_fragil.py` | elipse do rosto, inserção da semi-frágil, manipulações de treino e chave |
| `pontos_rosto.py` | elipse posicionada pelos pontos do rosto e aumento geométrico do treino |
| `preparar_pontos_scrfd.py` | detecta os 5 pontos do rosto (SCRFD-10G) de cada imagem e salva em `pontos_scrfd/` |
| `pontos_scrfd/` | pontos do SCRFD do CelebA-HQ (`train.npz`, `val.npz`) e do LFW (`lfw_2000.npz`) |
| `train_fragil.py` | treino da semi-frágil com a robusta congelada |
| `avaliar_marca_dupla.py` | avaliação da marca dupla (origem + detecção) com 16 ataques e, opcionalmente, 7 deepfakes |
| `comparar_deslocado.py` | avaliação com o rosto fora do centro (deslocado, reduzido e girado) |
| `analise_limiar.py` | gráficos da escolha do limiar (`my_tests/analise_limiar/`) |
| `analise_fourier.py` | espectro de Fourier das marcas e ataque de remoção espectral |
| `attacks.py` | ataques da versão 3 + os conjuntos da semi-frágil (`benigno`, `benigno_realista` e `benigno_forte`) |
| `watermark_embedding.py`, `watermark_extraction.py` | redes de marcação e extração (as mesmas da versão 3: sem SE, com a escala fixa da entrada) |
| `deepfake_attack.py` | chamada dos modelos de deepfake externos |
| `collect_image_by_diff.py`, `watermark_diff.py` | marcar uma imagem (com `--fragil`, as duas marcas) e visualizar a diferença |
| `gerar_figura_marca_dupla.py`, `gerar_figura_arquitetura.py` | figuras da arquitetura (`my_tests/arquitetura/`) |
| `train.py` | treino da robusta (o mesmo da versão 3) |
| `output/checkpoints/robusta.pth`, `output/checkpoints/semifragil.pth` | checkpoints do modelo atual |
| `utils.py` | DWT/DCT em blocos e funções auxiliares |
| `environment.yml` | ambiente conda |
