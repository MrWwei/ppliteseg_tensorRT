export LD_LIBRARY_PATH=/home/ubuntu/cudnn-linux-x86_64-8.4.1.50_cuda11.6-archive/lib:$LD_LIBRARY_PATH
# python tools/export.py \
#        --config configs/quick_start/pp_liteseg_optic_disc_512x512_1k.yml \
#        --model_path output/best_model/model.pdparams \
#        --save_dir output/inference_model --input_shape 32 3 1024 1024

python tools/export.py \
       --config configs/pidnet/pidnet_small_cityscapes_1024x1024_120k.yml \
       --model_path output_pidnet_resize/best_model/model.pdparams \
       --save_dir output_pidnet_resize/inference_model --input_shape -1 3 1024 1024



paddle2onnx --model_dir output_pidnet_resize/inference_model \
            --model_filename model.pdmodel \
            --params_filename model.pdiparams \
            --opset_version 12 \
            --save_file output_pidnet_resize/inference_model/output.onnx
