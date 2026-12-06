"""Construire et exécuter le workflow à l'aide des widgets Orange."""

import json
import time
from pathlib import Path

import numpy as np
from AnyQt.QtCore import Qt
from AnyQt.QtWidgets import QApplication, QGraphicsView
from Orange.data import DiscreteVariable
from Orange.widgets.data.owdatasampler import OWDataSampler
from Orange.widgets.data.owfile import OWFile
from Orange.widgets.model.owrandomforest import OWRandomForest
from Orange.widgets.utils.domaineditor import Column, Place
from orangecanvas.canvas.scene import CanvasScene
from orangecanvas.registry import WidgetDescription, WidgetRegistry
from orangecontrib.explain.widgets.owexplainmodel import OWExplainModel
from orangecontrib.explain.widgets.owexplainprediction import OWExplainPrediction
from orangecontrib.explain.widgets.owice import OWICE
from orangecontrib.explain.widgets.owpermutationimportance import OWPermutationImportance
from orangewidget.workflow.widgetsscheme import WidgetsScheme


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/tp8"
WORKFLOW = ROOT / "workflows/explication-tp8.ows"


def attendre(app, condition, description):
    limite = time.monotonic() + 120
    while not condition():
        app.processEvents()
        if time.monotonic() >= limite:
            raise TimeoutError(description)
        time.sleep(0.02)


def ajouter(scheme, classe, titre, position, **proprietes):
    desc = WidgetDescription(**classe.get_widget_description())
    node = scheme.new_node(desc, title=titre, position=position, properties=proprietes)
    return node, scheme.widget_for_node(node)


def ouvrir_csv(widget, nom, cible=None):
    widget.add_path(str(ROOT / "data" / nom))
    widget.load_data()
    if widget.data is None:
        raise ValueError(f"CSV illisible : {nom}")
    for variable in widget.domain_editor.model().variables:
        if variable[Column.name] in {"nuit", cible}:
            variable[Column.tpe] = DiscreteVariable
        if variable[Column.name] == cible:
            variable[Column.place] = Place.class_var
    widget.apply_domain_edit()


def capture(app, widget, nom, largeur=1060, hauteur=570):
    widget.setAttribute(Qt.WA_DontShowOnScreen)
    widget.resize(largeur, hauteur)
    widget.show()
    app.processEvents()
    if not widget.grab().save(str(REPORTS / f"orange_{nom}.png")):
        raise OSError(f"Capture impossible : {nom}")


def main():
    app = QApplication([])
    REPORTS.mkdir(parents=True, exist_ok=True)
    WORKFLOW.parent.mkdir(parents=True, exist_ok=True)
    scheme = WidgetsScheme(title="TP08 · Explicabilité", env={"basedir": str(WORKFLOW.parent)})
    source, fichier = ajouter(scheme, OWFile, "Transactions", (90, 160))
    cas, fichier_cas = ajouter(scheme, OWFile, "Mme Benali", (300, 415))
    sampler, echantillon = ajouter(scheme, OWDataSampler, "Échantillon 75 %", (290, 160),
                                   sampleSizePercentage=75, use_seed=True, stratify=True)
    forest, _ = ajouter(scheme, OWRandomForest, "Forêt · 100 arbres", (510, 77),
                        n_estimators=100, use_random_state=True)
    imp, importance = ajouter(scheme, OWPermutationImportance, "Feature Importance", (750, 77))
    glob, globales = ajouter(scheme, OWExplainModel, "Explain Model", (750, 180))
    ice, courbe = ajouter(scheme, OWICE, "ICE · montant", (750, 280))
    loc, locale = ajouter(scheme, OWExplainPrediction, "Explain Prediction", (750, 405))

    scheme.new_link(source, "Data", sampler, "Data")
    scheme.new_link(sampler, "Data Sample", forest, "Data")
    for node in (imp, glob, ice, loc):
        scheme.new_link(forest, "Model", node, "Model")
    for node in (imp, glob, ice):
        scheme.new_link(sampler, "Remaining Data", node, "Data")
    scheme.new_link(sampler, "Data Sample", loc, "Background Data")
    scheme.new_link(cas, "Data", loc, "Data")
    ouvrir_csv(fichier, "transactions.csv", cible="fraude")
    ouvrir_csv(fichier_cas, "benali.csv")

    attendre(app, lambda: locale.model is not None and locale.data is not None
             and locale.background_data is not None and importance.model is not None
             and courbe.model is not None and globales.model is not None, "Signaux Orange")
    score = importance._score_combo.findText("AUC")
    if score < 0:
        raise ValueError("Score AUC introuvable")
    importance.score_index = score
    importance.start(importance.run, *importance.get_runner_parameters())
    for widget in (globales, courbe, locale):
        widget.target_index = widget._target_combo.findText("1")
        if widget.target_index < 0:
            raise ValueError("Classe fraude introuvable")
    courbe.feature = courbe.data.domain["montant"]
    courbe._run()
    attendre(app, lambda: all(widget.task is None for widget in
                               (importance, globales, courbe, locale)), "Calcul des explications")
    locale.update_scene()
    globales.update_scene()
    local = locale._OWExplainPrediction__results
    ice_result = courbe._OWICE__results
    assert local is not None and ice_result is not None and globales.results is not None
    assert importance.results is not None
    assert len(echantillon.data) == 5000 and len(locale.background_data) == 3750
    assert courbe.feature.name == "montant"
    contributions = dict(zip(
        (v.name for v in local.transformed_data.domain.attributes),
        local.values[locale.target_index][0].tolist(),
    ))
    prediction = float(local.predictions[0][locale.target_index])
    base = float(local.base_value[locale.target_index])
    np.testing.assert_allclose(base + sum(contributions.values()), prediction, atol=1e-5)
    resultat = {
        "prediction": prediction,
        "base": base,
        "contributions": contributions,
        "permutation_auc": dict(zip(importance.results.names, importance.results.x.mean(axis=1).tolist())),
        "shap_global_moyenne_absolue": dict(zip(
            globales.results.names, np.abs(globales.results.x[globales.target_index]).mean(axis=0).tolist(),
        )),
        "ice_montant": {
            "x": ice_result.x_data.tolist(),
            "moyenne": ice_result.y_average[courbe.target_index].tolist(),
        },
    }
    with WORKFLOW.open("wb") as fichier_workflow:
        scheme.save_to(fichier_workflow, pickle_fallback=True)
    for widget, nom in ((importance, "importance"), (globales, "modele"),
                        (courbe, "ice"), (locale, "benali")):
        capture(app, widget, nom)

    registry = WidgetRegistry()
    descriptions = set()
    for node in scheme.nodes:
        if node.description.qualified_name not in descriptions:
            registry.register_widget(node.description)
            descriptions.add(node.description.qualified_name)
    scene = CanvasScene()
    scene.set_registry(registry)
    scene.set_scheme(scheme)
    vue = QGraphicsView(scene)
    vue.setAttribute(Qt.WA_DontShowOnScreen)
    vue.resize(1060, 620)
    vue.show()
    app.processEvents()
    vue.fitInView(scene.itemsBoundingRect().adjusted(-38, -30, 38, 30), Qt.KeepAspectRatio)
    capture(app, vue, "workflow", 1060, 620)
    sortie = json.dumps(resultat, indent=2)
    (REPORTS / "orange.json").write_text(sortie + "\n", encoding="utf-8")
    print(sortie)


if __name__ == "__main__":
    main()
