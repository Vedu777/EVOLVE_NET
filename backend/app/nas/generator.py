"""Reproducible generation and genetic operators for valid CNN genomes."""
import random
from .genome import CONV_BLOCKS, Genome, LayerGene, validate_genome


class RandomGenerator:
    def __init__(self, input_shape=(3, 32, 32), num_classes=10, seed=0,
                 min_conv=1, max_conv=3, max_channels=128, max_width=256, max_depth=24,
                 channel_options=(16,32,64,128), hidden_width_options=(32,64,128,256),
                 kernel_options=(3,), activation_options=("relu","gelu"),dropout_rates=(.2,), depthwise=False):
        if min_conv < 1 or max_conv < min_conv: raise ValueError("Invalid convolution depth range")
        if max_channels < 1 or max_width < 1 or max_depth < 6: raise ValueError("Architecture limits are too small")
        self.input_shape, self.num_classes = tuple(input_shape), num_classes
        self.rng, self.min_conv, self.max_conv = random.Random(seed), min_conv, max_conv
        self.max_channels, self.max_width, self.max_depth = max_channels, max_width, max_depth
        self.channel_options=tuple(sorted({int(value) for value in channel_options
                                          if 1 <= int(value) <= max_channels}))
        self.hidden_width_options=tuple(sorted({int(value) for value in hidden_width_options
                                                if 1 <= int(value) <= max_width}))
        self.kernel_options=tuple(sorted({int(value) for value in kernel_options
                                          if int(value) in (1,3,5,7)}))
        self.activation_options=tuple(dict.fromkeys(activation_options))
        self.dropout_rates=tuple(sorted({float(value) for value in dropout_rates if 0<=float(value)<1}))
        self.depthwise=bool(depthwise)
        if self.depthwise and not any(value>1 for value in self.kernel_options):
            raise ValueError("Depthwise separable blocks need a kernel size of 3 or more")
        self._injected_genomes=[]
        if not self.channel_options or not self.hidden_width_options or not self.kernel_options or not self.dropout_rates:
            raise ValueError("Configured channel, hidden-width, and kernel choices must include valid values")
        if not self.activation_options or any(value not in ("relu","leaky_relu","gelu") for value in self.activation_options):
            raise ValueError("activation_options must contain supported activation names")

    def generate(self):
        if self._injected_genomes:
            injected=self._injected_genomes.pop(0)
            validate_genome(injected,max_depth=self.max_depth,
                            max_channels=self.max_channels,max_width=self.max_width)
            return injected.clone()
        for _ in range(100):
            layers = []
            for _ in range(self.rng.randint(self.min_conv, self.max_conv)):
                channels = self.rng.choice(self.channel_options)
                roll = self.rng.random()
                if roll < .2:
                    layers.append(LayerGene("residual",{"out_channels":channels,"kernel_size":self.rng.choice(self.kernel_options),
                        "stride":self.rng.choice([1,2])}))
                elif self.depthwise and roll < .45:
                    layers.append(LayerGene("depthwise_separable",{"out_channels":channels,
                        "kernel_size":self.rng.choice([k for k in self.kernel_options if k>1]),"stride":self.rng.choice([1,2])}))
                else:
                    kernel=self.rng.choice(self.kernel_options)
                    layers += [LayerGene("conv", {"out_channels": channels, "kernel_size": kernel, "padding": kernel//2}),
                               LayerGene("batch_norm"), LayerGene(self.rng.choice(self.activation_options))]
                if self.rng.random() < .5: layers.append(LayerGene("max_pool", {"kernel_size": 2}))
            layers += [LayerGene("global_avg_pool"), LayerGene("flatten")]
            if self.rng.random() < .5:
                layers += [LayerGene("linear", {"out_features": self.rng.choice(self.hidden_width_options)}),
                           LayerGene(self.rng.choice(self.activation_options)),
                           LayerGene("dropout", {"rate": self.rng.choice(self.dropout_rates)})]
            layers.append(LayerGene("classifier", {"out_features": self.num_classes}))
            genome = Genome(self.input_shape, self.num_classes, layers)
            try:
                validate_genome(genome, max_depth=self.max_depth,
                                max_channels=self.max_channels, max_width=self.max_width)
                return genome
            except ValueError:
                continue
        raise ValueError("Could not generate a valid genome under the configured constraints")

    def inject_candidates(self,count=1,*,exclude_ids=()):
        """Queue fresh valid architectures; the normal search budget still pays to score them."""
        if int(count)<1: raise ValueError("count must be positive")
        pending=self._injected_genomes
        self._injected_genomes=[]
        excluded=set(exclude_ids)|{genome.architecture_id for genome in pending}
        created=[]; attempts=max(int(count)*20,20)
        while len(created)<int(count) and attempts:
            attempts-=1; genome=self.generate()
            if genome.architecture_id in excluded: continue
            excluded.add(genome.architecture_id); created.append(genome)
        self._injected_genomes=created+pending
        return [genome.architecture_id for genome in created]

    def population(self, size):
        if size < 1: raise ValueError("Population size must be positive")
        population = []
        seen = set()
        attempts = max(size * 20, 100)
        while len(population) < size and attempts:
            genome = self.generate(); attempts -= 1
            if genome.architecture_id not in seen:
                population.append(genome); seen.add(genome.architecture_id)
        if len(population) < size:
            raise ValueError(f"Search space produced only {len(population)} unique genomes for population size {size}")
        return population


def generator_operator_options(generator):
    """Pass a generator's configured choices through mutation operators."""
    return {"channel_options":getattr(generator,"channel_options",(16,32,64,128)),
            "hidden_width_options":getattr(generator,"hidden_width_options",(32,64,128,256)),
            "kernel_options":getattr(generator,"kernel_options",(1,3,5)),
            "activation_options":getattr(generator,"activation_options",("relu","leaky_relu","gelu")),
            "dropout_rates":getattr(generator,"dropout_rates",(0.0,.1,.25,.4,.5)),
            "depthwise":getattr(generator,"depthwise",False)}


def mutate(genome, rng=None, *, max_channels=512, max_width=2048, max_depth=24,
           channel_options=(16,32,64,128), hidden_width_options=(32,64,128,256),
           kernel_options=(1,3,5,7), activation_options=("relu","leaky_relu","gelu"),
           dropout_rates=(0.0,.1,.25,.4,.5), depthwise=False):
    rng = rng or random.Random()
    choices = ["channels", "kernel", "activation", "dropout", "dense", "pooling", "residual", "add_conv", "remove_conv"]
    if depthwise: choices.append("depthwise")
    separable_kernels=[int(x) for x in kernel_options if int(x) in (3,5,7)]
    for operation in rng.sample(choices, len(choices)):
        child = genome.clone()
        convs = [i for i, gene in enumerate(child.layers) if gene.type == "conv"]
        feature_blocks = [i for i, gene in enumerate(child.layers) if gene.type in CONV_BLOCKS]
        blocks = [i for i,gene in enumerate(child.layers) if gene.type in CONV_BLOCKS]
        flatten = next(i for i, gene in enumerate(child.layers) if gene.type == "flatten")
        classifier = next(i for i, gene in enumerate(child.layers) if gene.type == "classifier")
        head = child.layers[flatten + 1:classifier]
        if operation == "channels" and feature_blocks:
            gene = child.layers[rng.choice(feature_blocks)]
            choices=[int(x) for x in channel_options if int(x)<=max_channels]
            if choices: gene.params["out_channels"] = rng.choice(choices)
        elif operation == "kernel" and feature_blocks:
            gene = child.layers[rng.choice(feature_blocks)]
            kernel = rng.choice([int(x) for x in kernel_options if int(x) in (1,3,5,7)])
            gene.params["kernel_size"] = kernel
            if gene.type == "conv": gene.params["padding"] = kernel // 2
            if gene.type == "depthwise_separable" and kernel == 1: continue
        elif operation == "activation":
            activations = [i for i, gene in enumerate(child.layers) if gene.type in ("relu", "leaky_relu", "gelu")]
            if activations:
                idx = rng.choice(activations)
                available=[x for x in activation_options if x != child.layers[idx].type]
                if available: child.layers[idx].type = rng.choice(available)
        elif operation == "dropout":
            drops = [gene for gene in head if gene.type == "dropout"]
            if drops: drops[0].params["rate"] = rng.choice(dropout_rates)
            elif any(gene.type == "linear" for gene in head):
                rates=[rate for rate in dropout_rates if rate>0]
                if not rates: continue
                head.append(LayerGene("dropout", {"rate": rng.choice(rates)}))
                child.layers[flatten + 1:classifier] = head
        elif operation == "dense":
            dense_positions = [i for i, gene in enumerate(head) if gene.type == "linear"]
            if dense_positions:
                choices=[int(x) for x in hidden_width_options if int(x)<=max_width]
                if choices: head[dense_positions[0]].params["out_features"] = rng.choice(choices)
            else:
                choices=[int(x) for x in hidden_width_options if int(x)<=max_width]
                if not choices: continue
                head[0:0] = [LayerGene("linear", {"out_features": rng.choice(choices)}), LayerGene(rng.choice(activation_options))]
                child.layers[flatten + 1:classifier] = head
        elif operation == "pooling":
            pools = [gene for gene in child.layers if gene.type in ("max_pool", "avg_pool")]
            if pools:
                pool = rng.choice(pools)
                pool.type = "avg_pool" if pool.type == "max_pool" else "max_pool"
                pool.params["kernel_size"] = rng.choice([2, 3])
                pool.params["stride"] = pool.params["kernel_size"]
        elif operation == "residual":
            residuals=[i for i,gene in enumerate(child.layers) if gene.type=="residual"]
            if residuals:
                position=rng.choice(residuals); gene=child.layers[position]
                child.layers[position:position+1]=[LayerGene("conv",{"out_channels":gene.params["out_channels"],
                    "kernel_size":gene.params["kernel_size"],"padding":gene.params["kernel_size"]//2}),
                    LayerGene("batch_norm"),LayerGene("relu")]
            elif convs:
                position=rng.choice(convs); gene=child.layers[position]
                if position+2 < len(child.layers) and child.layers[position+1].type=="batch_norm":
                    child.layers[position:position+3]=[LayerGene("residual",{"out_channels":gene.params["out_channels"],
                        "kernel_size":gene.params["kernel_size"],"stride":gene.params.get("stride",1)})]
        elif operation == "depthwise" and separable_kernels:
            separable=[i for i,gene in enumerate(child.layers) if gene.type=="depthwise_separable"]
            if separable and (not convs or rng.random()<.5):
                position=rng.choice(separable); gene=child.layers[position]
                child.layers[position:position+1]=[LayerGene("conv",{"out_channels":gene.params["out_channels"],
                    "kernel_size":gene.params["kernel_size"],"padding":gene.params["kernel_size"]//2,
                    "stride":gene.params.get("stride",1)}),LayerGene("batch_norm"),LayerGene("relu")]
            elif convs:
                position=rng.choice(convs); gene=child.layers[position]
                kernel=gene.params["kernel_size"] if gene.params["kernel_size"] in separable_kernels else rng.choice(separable_kernels)
                # The block brings its own normalisation and activation, so drop the ones that followed.
                end=position+1
                while end < len(child.layers) and child.layers[end].type in ("batch_norm","relu","leaky_relu","gelu"): end+=1
                child.layers[position:end]=[LayerGene("depthwise_separable",{"out_channels":gene.params["out_channels"],
                    "kernel_size":kernel,"stride":min(2,gene.params.get("stride",1))})]
        elif operation == "add_conv" and len(blocks) < 5:
            position = next(i for i, gene in enumerate(child.layers) if gene.type == "global_avg_pool")
            channels = rng.choice([int(x) for x in channel_options if int(x)<=max_channels])
            kernel=rng.choice([int(x) for x in kernel_options if int(x) in (1,3,5,7)])
            child.layers[position:position] = [LayerGene("conv", {"out_channels": channels, "kernel_size": kernel, "padding": kernel//2}),
                                                 LayerGene("batch_norm"), LayerGene(rng.choice(activation_options))]
        elif operation == "remove_conv" and len(blocks) > 1:
            position = rng.choice(blocks)
            following=next((i for i in blocks if i>position),len(child.layers))
            del child.layers[position:following]
        else:
            continue
        try:
            validate_genome(child, max_depth=max_depth, max_channels=max_channels, max_width=max_width)
            if child.architecture_id != genome.architecture_id: return child
        except (ValueError, KeyError, TypeError):
            continue
    return genome.clone()


def crossover(left, right, rng=None, *, max_channels=512, max_width=2048, max_depth=24):
    """Recombine compatible convolution blocks and dense heads, then validate."""
    rng = rng or random.Random()
    child = left.clone()
    def convolution_blocks(genome):
        conv_positions=[i for i,gene in enumerate(genome.layers) if gene.type in CONV_BLOCKS]
        pool_position=next(i for i,gene in enumerate(genome.layers) if gene.type == "global_avg_pool")
        return [genome.layers[start:(conv_positions[i+1] if i+1 < len(conv_positions) else pool_position)]
                for i,start in enumerate(conv_positions)]

    def hidden_head(genome):
        flatten = next(i for i, gene in enumerate(genome.layers) if gene.type == "flatten")
        classifier = next(i for i, gene in enumerate(genome.layers) if gene.type == "classifier")
        return genome.layers[flatten + 1:classifier]
    try:
        if left.input_shape != right.input_shape or left.num_classes != right.num_classes:
            raise ValueError("Parents use different task specifications")
        left_blocks,right_blocks=convolution_blocks(left),convolution_blocks(right)
        left_cut=rng.randrange(len(left_blocks)+1)
        right_cut=rng.randrange(len(right_blocks)+1)
        blocks=left_blocks[:left_cut]+right_blocks[right_cut:]
        if not blocks: blocks=[rng.choice(left_blocks+right_blocks)]
        chosen = hidden_head(right) if rng.random() < .5 else hidden_head(left)
        gap=next(i for i,gene in enumerate(left.layers) if gene.type == "global_avg_pool")
        flatten=next(i for i,gene in enumerate(left.layers) if gene.type == "flatten")
        classifier=next(i for i,gene in enumerate(left.layers) if gene.type == "classifier")
        child.layers=([LayerGene(g.type,dict(g.params)) for block in blocks for g in block]
            + [LayerGene(g.type,dict(g.params)) for g in left.layers[gap:flatten+1]]
            + [LayerGene(g.type,dict(g.params)) for g in chosen]
            + [LayerGene(g.type,dict(g.params)) for g in left.layers[classifier:]])
        validate_genome(child, max_depth=max_depth, max_channels=max_channels, max_width=max_width)
        return child
    except (ValueError, KeyError, TypeError, StopIteration):
        validate_genome(left, max_depth=max_depth, max_channels=max_channels, max_width=max_width)
        return left.clone()
