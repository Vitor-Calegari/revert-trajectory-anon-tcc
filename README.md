# TCC: Estudo da privacidade de dados de trajetória em um data lake automotivo

Código para reproduzir os experimentos do TCC sobre trajetórias discretizadas em grade e deslocadas.

| Pasta | Conteúdo |
|---|---|
| `comum/` | registro, download e leitura dos datasets, caminhos, projeção e malha viária |
| `pipeline/` | anonimização descrita no TCC (`anonimizar.py`), ataques `ataque_global.py` e `ataque_por_usuario.py`, paradas, risco, `executar.py`, ataque de visita e experimentos controlados |
| `relatorio/` | figuras e tabelas do TCC |
| `vendor/` | download do TrajectGuard (Gomes et al., IEEE Access, 2024), usado no cálculo de risco |

## Requisitos

- Python 3.13.
- `kaggle.json` na raiz do repositório, para baixar o Porto Taxi pela CLI do Kaggle. O token é gerado em kaggle.com, em *Settings → API → Create New Token*.
- Pasta `sumo_bundle` em `dados/downloads/`, para o SUMO, que não tem URL pública.

## Execução

```bash
pip install -r requirements.txt
python -m vendor.fetch_trajectguard
python -m comum.baixar_datasets
```

Para cada dataset (`sumo`, `nyc_matbuilder`, `foursquare_nyc`, `porto_taxi`):

```bash
python -m pipeline.executar --dataset porto_taxi   # anonimização, ataques e risco
```

Depois de rodar o pipeline nos quatro datasets:

```bash
python -m pipeline.ataque_visita
python -m pipeline.experimentos_controlados usuarios
python -m pipeline.experimentos_controlados periodo
python -m relatorio.caracterizacao_datasets
python -m relatorio.tabelas_reversao
python -m relatorio.figura_resultados_dataset
python -m relatorio.figura_proximidade_vias
python -m relatorio.figura_registro_imagens
python -m relatorio.figura_reversao_por_usuario
```

## Saídas

| Caminho | Conteúdo |
|---|---|
| `dados/anonimizados/<ds>/{global,por_usuario}/` | dados publicados por grade (`user`, `time`, `x_m`, `y_m`) |
| `dados/gabarito/<ds>/` | pseudônimos e deslocamentos verdadeiros, usados só para avaliar os ataques |
| `dados/cache/` | projeções, malha viária, paradas e riscos por usuário |
| `resultados/<ds>/` | resultados dos ataques e `risco.csv` |
| `resultados/` | tabelas dos experimentos e do relatório |
| `resultados/figuras/` | figuras do TCC |
