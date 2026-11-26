"""Integração experimental e arquivos de saída, sempre em diretórios temporários."""
import csv

from src.output import folders
from src.experiments import exp1_quadratic, exp2_robustness_sensitivity, exp3_performance


def test_exp1_essential_figures_and_tables(monkeypatch, tmp_path):
    out = folders('exp1_quadratic',root=tmp_path)
    monkeypatch.setattr(exp1_quadratic, 'FIGURES',out['figures'])
    monkeypatch.setattr(exp1_quadratic, 'TABLES',out['tables'])
    monkeypatch.setattr(exp1_quadratic, 'LOGS',out['logs'])
    monkeypatch.setattr(exp1_quadratic, 'AUX_FIGURES',out['figures']/'auxiliares')
    error=exp1_quadratic.experiment_stability()
    slopes=exp1_quadratic.experiment_accuracy()
    assert error < 1e-9
    assert 0.85 < slopes['EF'] < 1.15
    assert 0.85 < slopes['EB'] < 1.15
    assert (out['figures']/'01_estabilidade.png').is_file()
    assert (out['figures']/'03_erro_temporal.png').is_file()
    assert (out['tables']/'03_erro_temporal.csv').is_file()


def test_exp2_single_program_writes_chosen_analysis(monkeypatch,tmp_path):
    monkeypatch.setattr(exp2_robustness_sensitivity,'folders',
                        lambda name: folders(name,root=tmp_path))
    exp2_robustness_sensitivity.main('convergencia', piloto=True)
    out=tmp_path/'exp2_robustness_sensitivity'
    assert (out/'figures'/'auxiliares/convergencia_separavel.png').is_file()
    assert (out/'figures'/'auxiliares/limite_contracao.png').is_file()
    with (out/'tables'/'auxiliares/convergencia_separavel_resumo.csv').open(encoding='utf-8') as fp:
        rows=list(csv.DictReader(fp))
    assert len(rows)==3
    assert any(r['metodo']=='EB' for r in rows)


def test_exp3_all_scenarios_preserved_and_no_hidden_missing(monkeypatch,tmp_path):
    rows,comparison=exp3_performance.main(
        dimensions=(6,), kappas=(10,), repeats=2, max_steps=200,
        scenarios=('extremos','multimodal'), output_root=tmp_path)
    assert len(rows)==6
    assert len(comparison)==2
    assert all(r['status']=='Converged' for r in rows)
    out=tmp_path/'exp3_performance'
    assert len(list((out/'figures').glob('*.png')))==4
    assert (out/'tables'/'02_tempos_repeticoes.csv').is_file()
    assert (out/'logs'/'config.json').is_file()
    assert (out/'figures'/'01_condicionamento_iteracoes.png').is_file()
    assert (out/'figures'/'02_dimensao_tempo.png').is_file()
    assert (out/'figures'/'03_razao_tempos_ef_eb.png').is_file()
    assert (out/'figures'/'00_comparacao_resolvedores_eb.png').is_file()
    with (out/'tables'/'00_selecao_resolvedor_eb.csv').open(encoding='utf-8') as fp:
        preselection = list(csv.DictReader(fp))
    assert len(preselection) == 4
    assert sum(r['selecionado']=='True' for r in preselection) == 1
    assert all(r['elegivel']=='True' for r in preselection)
    assert set(r['metodo'] for r in rows) == {'EF-direto','EF-Gram', comparison[0]['resolvedor_EB']}
    assert all('f_final' in r for r in rows)
    assert {r['condicao_inicial'] for r in rows} == {
        'Modos espectrais extremos', 'Múltiplas componentes espectrais'}
    assert all('composicao_espectral' in r for r in rows)
    assert all(c['condicao_inicial'] for c in comparison)
    import json
    config = json.loads((out/'logs'/'config.json').read_text(encoding='utf8'))
    assert config['scenarios'] == ['extremos', 'multimodal']
    assert config['cenario_graficos'] == ['extremos']
    with (out/'tables'/'03_comparacao_tempo_ef_eb.csv').open(encoding='utf8') as fp:
        assert {r['cenario'] for r in csv.DictReader(fp)} == {'extremos', 'multimodal'}
    for comp in comparison:
        ef = next(r for r in rows if r['cenario']==comp['cenario'] and r['metodo']=='EF-Gram')
        eb = next(r for r in rows if r['cenario']==comp['cenario'] and r['metodo']==comp['resolvedor_EB'])
        assert abs(comp['razao_EF_div_EB'] - ef['total_mediana_s']/eb['total_mediana_s']) < 1e-8


def test_exp3_nonconvergence_is_explicit_in_tables(monkeypatch, tmp_path):
    import pytest
    with pytest.raises(RuntimeError, match='Não há resolvedor EB válido'):
        exp3_performance.main(
            dimensions=(6,), kappas=(100,), repeats=2, max_steps=1,
            scenarios=('extremos',), output_root=tmp_path)
    out = tmp_path / 'exp3_performance'
    # Sem vencedor válido, não se pode calcular nem reutilizar razão EF/EB.
    assert not (out/'figures'/'03_razao_tempos_ef_eb.png').exists()
    assert not (out/'tables'/'03_comparacao_tempo_ef_eb.csv').exists()
    import json
    conf=json.loads((out/'logs'/'config.json').read_text())
    assert conf['resolvedor_EB_selecionado'] is None


def test_exp2_final_main_selection_is_compact():
    from src.experiments import exp2_robustness_sensitivity as module
    import inspect
    source = inspect.getsource(module.main)
    for name in ('acoplada_sensibilidade', 'forcamento', 'variacao_funcao',
                 'sensibilidade_discreta'):
        assert name in source
    assert "essential=('acoplada_sensibilidade','forcamento'" in source
