"""Bayesian Local Explanations for Simplified EIG (EAGLE)"""
import logging

from copy import deepcopy
from functools import reduce
from multiprocessing import Pool
import numpy as np
import operator as op
from tqdm import tqdm

import sklearn
import sklearn.preprocessing
from sklearn.linear_model import Ridge, Lasso
from lime import lime_image, lime_tabular

from bayes.regression import BayesianLinearRegression

LDATA, LINVERSE, LSCALED, LDISTANCES, LY = list(range(5))
#SDATA, SINVERSE, SY = list(range(3))

import time, numpy as np, gc
import torch

class BayesLocalExplanations:
    """Bayesian Local Explanations.

    This class implements the bayesian local explanations.
    """
    def __init__(self,
                 training_data,
                 data="image",
                 kernel="lime",
                 credible_interval=95,
                 mode="classification",
                 categorical_features=[],
                 discretize_continuous=True,
                 save_logs=False,
                 log_file_name="bayes.log",
                 width=0.75,
                 verbose=False):
        """Initialize the local explanations.

        Arguments:
            training_data: The 
            data: The type of data, either "image" or "tabular"
            kernel: The kernel to use, "lime"
            credible_interval: The % credible interval to use for the feature importance
                               uncertainty.
            mode: Whether to run with classification or regression.
            categorical_features: The indices of the categorical features, if in regression mode.
            save_logs: Whether to save logs from the run.
            log_file_name: The name of log file.
        """

        assert kernel in ["lime"], f"Kernel must be one of lime, not {kernel}"
        assert data in ["image", "tabular"], f"Data must be one of image or tabular, not {data}"
        assert mode in ["classification"], "Others modes like regression are not implemented"

        if save_logs:
            logging.basicConfig(filename=log_file_name,
                                filemode='a',
                                level=logging.INFO)

        logging.info("==============================================")
        logging.info("Initializing Bayes%s %s explanations", kernel, data)
        logging.info("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")

        self.cred_int = credible_interval
        self.data = data
        self.kernel = kernel
        self.mode = mode
        self.categorical_features = categorical_features
        self.discretize_continuous = discretize_continuous
        self.verbose = verbose
        self.width = width * np.sqrt(training_data.shape[1])

        logging.info("Setting mode to %s", mode)
        logging.info("Credible interval set to %s", self.cred_int)

        self.training_data = training_data
        self._run_init(training_data)

    def _run_init(self, training_data):
        if self.kernel == "lime":
            lime_tab_exp = lime_tabular.LimeTabularExplainer(training_data, 
                                                             mode=self.mode,
                                                             categorical_features=self.categorical_features,
                                                             discretize_continuous=self.discretize_continuous)
            self.lime_info = lime_tab_exp
        else:
            raise NotImplementedError

    def _log_args(self, args):
        """Logs arguments to function."""
        logging.info(args)


    def _lime_tabular_perturb_n_samples(self,
                                        data,
                                        n_samples):
        """Generates n_perturbations for LIME."""
        rdata, inverse = self.lime_info._LimeTabularExplainer__data_inverse(data_row=data, 
                                                                            num_samples=n_samples)
        scaled_data = (rdata - self.lime_info.scaler.mean_) / self.lime_info.scaler.scale_
        distances = sklearn.metrics.pairwise_distances(
            scaled_data,
            scaled_data[0].reshape(1, -1),
            metric='euclidean'
        ).ravel()
        return rdata, inverse, scaled_data, distances

    def _stack_tabular_return(self, existing_return, perturb_return):
        """Stacks data from new tabular return to existing return."""
        if len(existing_return) == 0:
            return perturb_return
        new_return = []
        for i, item in enumerate(existing_return):
            new_return.append(np.concatenate((item, perturb_return[i]), axis=0))
        return new_return

    def _select_indices_from_data(self, perturb_return, indices, predictions):
        """Gets each element from the perturb return according to indices, then appends the predictions."""
        # Previoulsy had this set to range(4)
        temp = [perturb_return[i][indices] for i in range(len(perturb_return))]
        temp.append(predictions)
        return temp
    
    def lime_tabular_simplified_eig_sample(self,
                                        data, 
                                        classifier_f,
                                        label,
                                        n_samples,
                                        eagle_batch_size,
                                        eagle_initial_points,
                                        to_consider,
                                        temperature=5e-3,
                                        existing_data=[]):
        """Simplified EIG sampling for LIME tabular.
        
        Implements Theorem 2 from EAGLE paper: greedy arg max of π(z) · z^T V_φ z.
        
        Args:
            data: Instance to explain
            classifier_f: Black-box classifier function
            label: Target label to explain
            n_samples: Total number of perturbations to collect
            eagle_batch_size: Number of samples per iteration
            eagle_initial_points: Number of random initial samples
            to_consider: Pool size of candidates to evaluate each iteration
            temperature: Deprecated, kept for backward compatibility (selection is now greedy)
            existing_data: Pre-existing perturbations (if any)
            
        Returns:
            List containing [rdata, inverse, scaled_data, distances, y]

        """

        
        current_n_perturbations = 0

        # Get initial random batch
        if len(existing_data) < eagle_initial_points:
            initial_perturbations = self._lime_tabular_perturb_n_samples(
                data, eagle_initial_points - len(existing_data))
            current_perturbations = self._stack_tabular_return(existing_data, initial_perturbations)
        else:
            current_perturbations = existing_data

        if self.verbose:
            pbar = tqdm(total=n_samples)
        
        current_perturbations = list(current_perturbations)
        current_n_perturbations += initial_perturbations[0].shape[0]
        
        # Store predictions on initial data
        current_perturbations.append(classifier_f(current_perturbations[LINVERSE])[:, label])
        if self.verbose:
            pbar.update(initial_perturbations[0].shape[0])
        
        # Iteratively sample up to n_samples 
        while current_n_perturbations < n_samples:
            
            current_batch_size = min(eagle_batch_size, n_samples - current_n_perturbations)

            
            blr = BayesianLinearRegression(percent=self.cred_int)
            weights = self._lime_kernel(current_perturbations[LDISTANCES], self.width)
            blr.fit(current_perturbations[LDATA], current_perturbations[LY], weights)
            
            
            candidate_perturbations = self._lime_tabular_perturb_n_samples(data, to_consider)
            candidate_data = candidate_perturbations[LDATA]
                        

            candidate_data_with_intercept = np.concatenate(
                (np.ones(candidate_data.shape[0])[:, None], candidate_data), axis=1)
            eig_scores = np.sum(
                (candidate_data_with_intercept @ blr.V_Phi) * candidate_data_with_intercept, 
                axis=1
            )
            
            pi_z = self._lime_kernel(candidate_perturbations[LDISTANCES], self.width)
            eig_scores *= pi_z
            
            if len(eig_scores) >= current_batch_size:
                selected_indices = np.argsort(eig_scores)[-current_batch_size:]
            else:
                selected_indices = np.arange(len(eig_scores))

            cy = classifier_f(candidate_perturbations[LINVERSE][selected_indices])[:, label]

            new_perturbations = self._select_indices_from_data(
                candidate_perturbations, selected_indices, cy)
            current_perturbations = self._stack_tabular_return(
                current_perturbations, new_perturbations)
            current_n_perturbations += new_perturbations[0].shape[0]

            if self.verbose:
                pbar.update(new_perturbations[0].shape[0])

        return current_perturbations


    def _lime_kernel(self, d, kernel_width):
        return np.sqrt(np.exp(-(d ** 2) / kernel_width ** 2))

    def _explain_bayes_lime(self,
                            data,
                            classifier_f,
                            label, 
                            ua_sampling,
                            cred_width,
                            n_samples,
                            max_n_samples,
                            eagle_batch_size,
                            eagle_initial_points,
                            ptg_initial_points,
                            to_consider):
        """Computes the bayeslime tabular explanations."""

        if n_samples is not None and not ua_sampling:
            logging.info("Generating bayeslime explanation with %s samples", n_samples)

            # Generate perturbations
            rdata, inverse, scaled_data, distances = self._lime_tabular_perturb_n_samples(data, n_samples)
            weights = self._lime_kernel(distances, self.width)
            y = classifier_f(inverse)[:, label]
            blr = BayesianLinearRegression(percent=self.cred_int)
            blr.fit(rdata, y, weights)
        # Focus sampling
        elif ua_sampling:
            logging.info("Starting focused sampling")
            if n_samples:
                logging.info("n_samples preset, running focused sampling up to %s samples", n_samples)
                logging.info("using batch size %s with %s initial points", eagle_batch_size, eagle_initial_points)
                focused_sampling_output = self.lime_tabular_simplified_eig_sample(data,
                                                                         classifier_f,
                                                                         label,
                                                                         n_samples,
                                                                         eagle_batch_size,
                                                                         eagle_initial_points,
                                                                         to_consider=to_consider,
                                                                         existing_data=[])
                rdata = focused_sampling_output[LDATA]
                distances = focused_sampling_output[LDISTANCES]
                y = focused_sampling_output[LY]

                blr = BayesianLinearRegression(percent=self.cred_int)
                weights = self._lime_kernel(distances, self.width)
                blr.fit(rdata, y, weights)
            else:
                raise NotImplementedError

        else:
            # PTG Step 1, get initial
            rdata, inverse, scaled_data, distances = self._lime_tabular_perturb_n_samples(data, ptg_initial_points)
            weights = self._lime_kernel(distances, self.width)
            y = classifier_f(inverse)[:, label]
            blr = BayesianLinearRegression(percent=self.cred_int)
            blr.fit(rdata, y, weights)    

            # PTG Step 2, get additional points needed
            n_needed = int(np.ceil(blr.get_ptg(cred_width)))
            if self.verbose:
                tqdm.write(f"Additional Number of perturbations needed is {n_needed}")
            ptg_rdata, ptg_inverse, ptg_scaled_data, ptg_distances = self._lime_tabular_perturb_n_samples(data, n_needed - ptg_initial_points)
            ptg_weights = self._lime_kernel(ptg_distances, self.width)

            rdata = np.concatenate((rdata, ptg_rdata), axis=0)
            inverse = np.concatenate((inverse, ptg_inverse), axis=0)
            scaled_data = np.concatenate((scaled_data, ptg_scaled_data), axis=0)
            distances = np.concatenate((distances, ptg_distances), axis=0)

            # Run final model
            ptgy = classifier_f(ptg_inverse)[:, label]
            y = np.concatenate((y, ptgy), axis=0)
            blr = BayesianLinearRegression(percent=self.cred_int)
            blr.fit(rdata, y, self._lime_kernel(distances, self.width))    

        # Format output for returning
        output = {
            "data": rdata,
            "y": y,
            "distances": distances,
            "blr": blr,
            "coef": blr.coef_,
            "max_coefs": None 
        }

        return output


    def explain(self,
                data,
                classifier_f,
                label,
                n_samples,
                eagle_batch_size,
                only_coef=False,
                only_blr=False,    
                ua_sampling=True,
                feature_selection=True,
                max_n_samples=10_000,
                eagle_initial_points=10,
                ptg_initial_points=20,
                to_consider=1000,            
                n_features=15,
                cred_width=1e-2,
                tag=None,
                enumerate_initial=True,
                max_coefs=None,
                l2=True):
        """Explain an instance.

        Arguments:
            data: The data instance to explain
            classifier_f: The classification function. This function should return
                          probabilities for each label, where if there are M labels
                          and N instances, the output is of shape (N, M).
            label: The label index to explain.
            cred_width: The width of the credible interval of the resulting explanation. 
            ua_sample: Whether to use uncertainty sampling. 
            n_samples: If specified, n_samples with override the width setting feature
                       and compute the explanation with n_samples.
            max_n_samples: The maximum number of samples to use. If the width is set to 
                           a very small value and many samples are required, this serves
                           as a point to stop sampling.
            eagle_sample_batch_size: The batch size of focus sampling.
            eagle_sample_initial_points: The number of perturbations to collect before starting
                                         focused sampling.
            ptg_initial_points: The number perturbations to collect before computing the ptg estimate.
            to_consider: The number of perturbations to consider in focused sampling.
            feature_selection: Whether to do feature selection using Ridge regression.
            n_features: The number of features to use in feature selection.
            tag: A tag to add the explanation.
            only_coef: Only return the explanation means.
            only_blr: Only return the bayesian regression object.
            l2: Whether to fit with l2 regression.
        Returns:
            explanation: The resulting feature importances, credible intervals, and bayes regression
                         object.
        """
        assert isinstance(data, np.ndarray), "Data must be numpy array. Note, this means that classifier_f \
                                              must accept numpy arrays."
        self._log_args(locals())

        if self.kernel == "lime" and self.data in ["tabular", "image"]:
            output = self._explain_bayes_lime(data, 
                                              classifier_f, 
                                              label, 
                                              ua_sampling, 
                                              cred_width, 
                                              n_samples, 
                                              max_n_samples,
                                              eagle_batch_size,
                                              eagle_initial_points,
                                              ptg_initial_points,
                                              to_consider)
        else: 
            pass

        output['tag'] = tag

        if only_coef:
            return output['coef']

        if only_blr:
            return output['blr']

        return output
    



def nCk(n, r):
    """n choose r

    From: https://stackoverflow.com/questions/4941753/is-there-a-math-ncr-function-in-python"""
    r = min(r, n-r)
    numer = reduce(op.mul, range(n, n-r, -1), 1)
    denom = reduce(op.mul, range(1, r+1), 1)
    return numer / denom


def do_exp(args):
    """Supporting function for the explanations."""
    i, data, init_kwargs, exp_kwargs, labels, max_coefs, pass_args = args
    def do(data_i, label):

        if pass_args is not None and pass_args.balance_background_dataset:
            init_kwargs['training_data'] = np.concatenate((data_i[None, :], np.zeros((1, data_i.shape[0]))), axis=0)

        exp = BayesLocalExplanations(**init_kwargs)
        exp_kwargs['tag'] = i
        exp_kwargs['label'] = label
        if max_coefs is not None:
            exp_kwargs['max_coefs'] = max_coefs[i]
        e = deepcopy(exp.explain(data_i, **exp_kwargs))
        return e
    if labels is not None:
        return do(data[i], labels[i])
    else:
        return do(data[i], exp_kwargs['label'])


def explain_many(all_data, init_kwargs, exp_kwargs, pool_size=1, verbose=False, labels=None, max_coefs=None, args=None):
    """Parallel explanations."""
    with Pool(pool_size) as p:
        if verbose: #this if not in eigfrom previouscode
            results = list(tqdm(p.imap(do_exp, [(i, all_data, init_kwargs, exp_kwargs, labels, max_coefs, args) for i in range(all_data.shape[0])])))
        else:
            results = p.map(do_exp, [(i, all_data, init_kwargs, exp_kwargs, labels, max_coefs, args) for i in range(all_data.shape[0])])
        return results