"""Runs in GNM's own environment (see head.py), not in photo2avatar's: python gnm_worker.py person.png out.npz"""

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def main(src: str, out: str) -> None:
    from gnm.prediction import gnm_loader
    from gnm.prediction.fitter import collection as C
    from gnm.prediction.fitter import first_order_fitter, forward, sample_data_loader
    from gnm.prediction.fitter import parameters as P
    from gnm.prediction.fitter.losses import face_losses
    from gnm.prediction.fitter.processors import box, intrinsics, landmark_weights, landmarks, pipeline, pnp_initializer
    from gnm.prediction.fitter.processors import gmr as gmr_processor
    from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import gmr
    from gnm.prediction.predictors import landmarks as landmark_models
    from gnm.prediction.predictors.detectors import iterative_detector
    from gnm.shape import gnm_jax, gnm_numpy

    im = Image.open(src).convert("RGBA")
    grey = Image.new("RGBA", im.size, (150, 150, 150, 255))
    grey.alpha_composite(im)
    with tempfile.TemporaryDirectory() as tmp:
        rgb = str(Path(tmp) / "person.png")
        grey.convert("RGB").save(rgb)
        sample = sample_data_loader.load_sample(rgb)

    kind = dict(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
    glr = landmark_models.LandmarkModel.from_remote(**kind, preset=catalog.LandmarkModelPreset("edge_xxs"))
    regressor = gmr.GMRModel.from_remote(**kind, preset=catalog.GMRModelPreset("vit_large"),
                                         signature="inference_with_camera_to_image")
    model = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, **kind)
    jax_model = gnm_jax.GNM.from_gnm(model)
    builder = collection_builder.CollectionBuilder.from_scenario(
        scenario.Scenario.SINGLE_PERSON_IMAGE, gnm_np=model, image_processor=sample.image_processor)

    def project(parameters, collection):
        return forward.landmark_fitting_forward(gnm_jnp=jax_model, parameters=parameters, collection=collection)

    fitter = first_order_fitter.FirstOrderFitter(stages=presets.single_image_preset(), forward_fn=project,
                                                 losses=face_losses.build_face_loss(gnm_np=model), verbose=False)
    steps = pipeline.ProcessorPipeline(processors=(
        builder.processors[0],
        box.IndependentImageBoxProcessor(detector=iterative_detector.IterativeDetector(model=glr)),
        landmarks.DenseLandmarksProcessor(model=glr, refinement_steps=0),
        *builder.processors[1:],
        landmark_weights.OutOfFrameWeightsProcessor(),
        intrinsics.IntrinsicsFromImageSizeProcessor(),
        gmr_processor.GMRProcessor(model=regressor, gnm_np=model),
        pnp_initializer.GNMPnPInitializer(gnm_np=model),
        fitter))
    seen, parameters = steps.process(C.Collection(), P.FittingParameters())
    fit = project(parameters, seen)
    names = [str(n) for n in model.vertex_group_names]
    groups = np.asarray(model.vertex_groups)
    np.savez(out, V=np.asarray(fit.vertices).reshape(-1, 3), F=np.asarray(model.triangles),
             skin=groups[names.index("skin_exterior")] > 0.5, ears=groups[names.index("ears")] > 0.3,
             lm2=np.asarray(fit.landmarks_2d).reshape(-1, 2), lm3=np.asarray(fit.landmarks_3d).reshape(-1, 3))


if __name__ == "__main__":
    main(*sys.argv[1:3])
