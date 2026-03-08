import numpy as np
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import knn
import helpers

np.random.seed(0)

def task_5_1_and_2(train_np, test_np):

    test_accuracy = []
    columns = ["dist_metric\k",1,10,100,1000]
    test_accuracy.append(["l1"])
    test_accuracy.append(["l2"])

    KNNClasses = dict()

    for i in range(2):
        for j in range(1,5):

            KNNClasses[(test_accuracy[i][0],columns[j])] = [knn.KNNClassifier( k=columns[j], distance_metric=test_accuracy[i][0]),0]
            KNNClasses[(test_accuracy[i][0],columns[j])][0].fit(train_np[:, 0:2], train_np[:, 2])
            y_test_prediction = KNNClasses[(test_accuracy[i][0],columns[j])][0].predict(test_np[:, 0:2])

            single_test_accuracy = round(np.sum(test_np[:, 2] == y_test_prediction)/test_np.shape[0],4)
            test_accuracy[i].append(single_test_accuracy)
            KNNClasses[(test_accuracy[i][0], columns[j])][1] = single_test_accuracy


    plt.figure(0, figsize=(10, 10))
    plt.axis('off')
    test_accuracy = plt.table(cellText=test_accuracy, colLabels=columns, loc='center')
    test_accuracy.scale(0.7, 2.7)
    test_accuracy.set_fontsize(20)
    plt.show()


    task5_2(KNNClasses[("l2",1)][0],KNNClasses[("l2",1000)][0],KNNClasses[("l1",1)][0],test_np)

def task5_2(k_max_l2,k_min_l2,k_max_l1,test_np):

    helpers.plot_decision_boundaries(k_max_l2, test_np[:,0:2], test_np[:,2],"Kmax_L2_model")
    helpers.plot_decision_boundaries(k_min_l2, test_np[:,0:2], test_np[:,2],"Kmin_L2_model")
    helpers.plot_decision_boundaries(k_max_l1, test_np[:,0:2], test_np[:,2],"Kmax_L1_model")


def task5_3(train_np,ADtest_np):

    knn_class = knn.KNNClassifier(k=5)
    knn_class.fit(train_np[:, 0:2], train_np[:, 2])

    anomalies_distances,I = knn_class.knn_distance(ADtest_np)

    anomaly_scores = np.argsort(np.sum(anomalies_distances,axis=1))[::-1]

    anomalies = AD_test_np[anomaly_scores[0:50]]
    non_anomaly = AD_test_np[anomaly_scores[50:]]

    #display
    plt.figure(0, figsize=(8, 6))
    plt.scatter(train_np[:,0],train_np[:,1],c="black",s=10,alpha=0.01)
    plt.scatter(anomalies[:,0],anomalies[:,1],c="red",s=10)
    plt.scatter(non_anomaly[:,0],non_anomaly[:,1],c="blue",s=10)
    plt.show()

def task6(train_np,validation_np,test_np):

    decision_trees = []

    for max_depth in [1,2,4,6,10,20,50,100]:
        for min_leaf_size in [50,100,1000]:
            decision_trees.append([DecisionTreeClassifier(max_depth=max_depth,max_leaf_nodes=min_leaf_size),0,0,0])
            decision_trees[-1][0].fit(train_np[:, 0:2], train_np[:, 2])

            # train accuracy
            y_pred = decision_trees[-1][0].predict(train_np[:, 0:2])
            accuracy = np.mean(y_pred == train_np[:, 2])
            decision_trees[-1][1] = accuracy

            # validation accuracy
            y_pred = decision_trees[-1][0].predict(validation_np[:, 0:2])
            accuracy = np.mean(y_pred == validation_np[:, 2])
            decision_trees[-1][2] = accuracy

            # test accuracy
            y_pred = decision_trees[-1][0].predict(test_np[:, 0:2])
            accuracy = np.mean(y_pred == test_np[:, 2])
            decision_trees[-1][3] = accuracy

    decision_trees_np = np.array(decision_trees)

    # best validation accuracy tree
    max_validation_index = np.argmax(decision_trees_np[:,2])
    max_validation_tree = decision_trees_np[max_validation_index,0]
    print("best validation accuracy = ", decision_trees_np[max_validation_index,2])
    print("train accuracy = ", decision_trees_np[max_validation_index,1])
    print("test accuracy = ", decision_trees_np[max_validation_index,3])

    plot_task6(max_validation_tree,test_np,"max validation tree")

    # best validation accuracy tree, 50 leaves
    max_validation_index = np.argmax(decision_trees_np[::3,2])*3
    max_validation_tree = decision_trees_np[max_validation_index,0]
    plot_task6(max_validation_tree,test_np,"(max validation, 50 leaves)")

    # best validation with max depth <= 6
    max_validation_index = np.argmax(decision_trees_np[:12, 2])
    max_validation_tree = decision_trees_np[max_validation_index, 0]
    plot_task6(max_validation_tree,test_np, "(max validation, max depth <= 6)")


def plot_task6(tree,test_np,title):
    helpers.plot_decision_boundaries(tree, test_np[:,0:2], test_np[:,2],"test_set "+ title)


def task6_7(train_np,validation_np,test_np):

    model = RandomForestClassifier(n_estimators=300, max_depth=6, n_jobs=4)
    model.fit(train_np[:, 0:2], train_np[:, 2])

    # train accuracy
    y_pred = model.predict(train_np[:, 0:2])
    train_accuracy = np.mean(y_pred == train_np[:, 2])

    # validation accuracy
    y_pred = model.predict(validation_np[:, 0:2])
    validation_accuracy = np.mean(y_pred == validation_np[:, 2])

    # test accuracy
    y_pred = model.predict(test_np[:, 0:2])
    test_accuracy = np.mean(y_pred == test_np[:, 2])

    print("random forest train accuracy = ", train_accuracy)
    print("random forest validation accuracy = ", validation_accuracy)
    print("random forest test accuracy = ", test_accuracy)

    plot_task6(model,test_np,"Random Forest")

def xg_boost(train_np,validation_np,test_np):
    model = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, n_jobs=4)

    model.fit(train_np[:, 0:2], train_np[:, 2])

    # train accuracy
    y_pred = model.predict(train_np[:, 0:2])
    train_accuracy = np.mean(y_pred == train_np[:, 2])

    # validation accuracy
    y_pred = model.predict(validation_np[:, 0:2])
    validation_accuracy = np.mean(y_pred == validation_np[:, 2])

    # test accuracy
    y_pred = model.predict(test_np[:, 0:2])
    test_accuracy = np.mean(y_pred == test_np[:, 2])

    print("XGBoost train accuracy = ", train_accuracy)
    print("XGBoost validation accuracy = ", validation_accuracy)
    print("XGBoost test accuracy = ", test_accuracy)

    plot_task6(model, test_np, "XGboost model")




if __name__ == '__main__':



    with (open("train.csv","r") as train_file):
        with open("test.csv","r") as test_file:

            train_array,col_train = helpers.read_data_demo(train_file)
            test_array,col_test = helpers.read_data_demo(test_file)

            print("Task 5")
            task_5_1_and_2(train_array, test_array)

            with open("AD_test.csv") as AD_test_file:
                AD_test_np, col_ADtest = helpers.read_data_demo(AD_test_file)
                task5_3(train_array, AD_test_np)

            with open("validation.csv","r") as validation_file:

                validation_array,col_validation = helpers.read_data_demo(validation_file)
                print("Task 6")
                task6(train_array,validation_array,test_array)
                task6_7(train_array,validation_array,test_array)
                print()
                print("XGboost model")
                xg_boost(train_array,validation_array,test_array)



